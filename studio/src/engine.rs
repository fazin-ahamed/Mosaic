use crate::{
    model::{self, Device, Model},
    mosaic,
};
use anyhow::{Context, Result, bail, ensure};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Config {
    #[serde(default)]
    pub ram_limit_gib: u32,
    #[serde(default)]
    pub more_vram: bool,
    #[serde(default)]
    pub backend: crate::native::WindowsBackend,
    pub model: Model,
    pub ctx: u32,
    pub gpu: bool,
    #[serde(default)]
    pub slots: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub reference_ms: [u64; 3],
    pub candidate_ms: [u64; 3],
    pub matched: usize,
    pub first_difference: Option<usize>,
    pub cache: bool,
    pub config: Config,
    pub device: String,
    pub build: String,
}
pub fn median(mut x: [u64; 3]) -> u64 {
    x.sort();
    x[1]
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Stats {
    #[serde(default)]
    pub limited: bool,
    pub total: u64,
    pub completion: u64,
    pub first_ms: Option<u64>,
    pub elapsed_ms: u64,
    pub decode_tps: Option<f64>,
}
#[derive(Clone)]
pub struct Engine {
    client: Client,
    url: String,
    key: String,
    pub name: String,
    pub ctx: u32,
    pub config: Option<Config>,
    pub run_dir: Option<PathBuf>,
    pub before_load: Option<Device>,
    pub build: String,
    pub device: String,
    _lease: Option<Arc<tempfile::NamedTempFile>>,
    exited: Arc<OnceLock<String>>,
}
fn gpu_confirmed(log: &str) -> bool {
    log.lines().any(|l| {
        l.contains("CUDA0")
            && l.split_once("model buffer size =")
                .and_then(|(_, v)| v.split_whitespace().next()?.parse::<f64>().ok())
                .is_some_and(|n| n > 0.)
    }) && log.lines().any(|l| {
        l.contains("offloaded ") && l.contains("layers to GPU") && !l.contains("offloaded 0/")
    })
}
fn local_client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(180))
        .build()?)
}
fn repo() -> PathBuf {
    crate::studio_dir().parent().unwrap().to_owned()
}
fn server() -> PathBuf {
    let standard = repo().join("research/qwen4-35b-a3b/runtime-b13024/llama-b13024/llama-server");
    if standard.is_file() {
        standard
    } else {
        mosaic::runtime().join("llama-server")
    }
}

pub fn has_draft_worker(ctx: u32) -> bool {
    let ctx = mosaic::window(ctx, mosaic::PAGED);
    if mosaic::draft_window(ctx) && mosaic::draft_path().is_file() {
        return true;
    }
    if !matches!(ctx, 8192 | mosaic::LONG) {
        return false;
    }
    let (path, _) = dflash_worker(ctx, mosaic::PAGED);
    cfg!(target_os = "linux")
        && repo()
            .join("research/qwen4-35b-a3b/spec/worker.sh")
            .is_file()
        && repo()
            .join("artifacts/goal_loop")
            .join(path)
            .join("work/live.so")
            .is_file()
}

// The portable draft can coexist with the local CUDA verifier. Only select
// the latter for its original checkpoint and fully provisioned runtime.
pub fn cached_draft(model: &Model, dev: &Device, ctx: u32) -> Option<u64> {
    cached_draft_in(&repo(), model, dev, ctx)
}

fn cached_draft_in(root: &Path, model: &Model, dev: &Device, ctx: u32) -> Option<u64> {
    let ctx = mosaic::window(ctx, mosaic::PAGED);
    if !cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || !model.unified
        || !matches!(ctx, 8192 | mosaic::LONG)
        || dev.sm != "8.6"
    {
        return None;
    }
    let artifacts = root.join("artifacts/goal_loop");
    let h = root.join("research/qwen4-35b-a3b");
    if model.path.parent()? != h.join("frontier/refresh/exact93")
        || !h.join("spec/worker.sh").is_file()
        || !h.join("spec/worker.py").is_file()
        || !h.join("budget45/build/df120/draft.so").is_file()
        || !h.join("frontier/refresh/draft/model.safetensors").is_file()
        || !artifacts
            .join("run-20261231-ora/prior/profiles.json")
            .is_file()
        || ![".venv-cu/bin/python", ".venv/bin/python"]
            .iter()
            .any(|s| root.join(s).is_file())
    {
        return None;
    }
    let packed = packed_profile(root, ctx);
    let candidates = if packed.is_some() {
        [mosaic::PAGED, mosaic::DFLASH]
    } else {
        [mosaic::DFLASH, mosaic::PAGED]
    };
    candidates.into_iter().find(|&slots| {
        let plan = mosaic::Ring::new(ctx, slots);
        let (dir, mode) = dflash_profile(ctx, slots, packed);
        let build = artifacts.join(dir);
        let cuda = match mode {
            None => h.join("budget45/build/df120"),
            Some("--shared") => artifacts.join("run-20270101-native/gpu1/work"),
            _ => artifacts.join("run-20270101-spec128/gpu/work"),
        };
        plan.slots == slots
            && plan.check(dev, ctx).is_ok()
            && build.join("build.json").is_file()
            && build.join("work/live.so").is_file()
            && cuda.join("libggml-cuda.so.1").is_file()
    })
}

// The optional local CUDA overlay is not part of the portable installer.
// The worker verifies the binary digests before loading any of these files.
// It verifies up to eight tokens per step. See spec/wide.py.
const WIDE: &str = "run-20270102-width/width-build21";
const ELASTIC: &str = "run-20270102-elastic/native4";
const PACKED: &str = "run-20270101-release/release-io1";

fn packed_profile(root: &Path, ctx: u32) -> Option<&'static str> {
    let artifacts = root.join("artifacts/goal_loop");
    if !matches!(ctx, 8192 | mosaic::LONG)
        || std::env::var("MOSAIC_PACKED_DRAFT").as_deref() == Ok("0")
        || std::env::var("MOSAIC_EXPERT_AIO").as_deref() == Ok("0")
        || (ctx == mosaic::LONG && std::env::var_os("MOSAIC_VICTIM_MIB").is_some())
        || !artifacts
            .join("run-20270102-cache-lab/q8build/draft.so")
            .is_file()
        || !artifacts
            .join("run-20270101-native/gpu1/work/libggml-cuda.so.1")
            .is_file()
    {
        return None;
    }
    let ready = |dir: &str| {
        let path = artifacts.join(dir);
        path.join("build.json").is_file() && path.join("work/live.so").is_file()
    };
    if ready(WIDE)
        && artifacts
            .join(WIDE)
            .join("work/libggml-cuda.so.1")
            .is_file()
        && std::env::var("MOSAIC_WIDE").as_deref() != Ok("0")
    {
        return Some(WIDE);
    }
    if ready(ELASTIC) && std::env::var("MOSAIC_PREFETCH").as_deref() != Ok("1") {
        return Some(ELASTIC);
    }
    (ctx == 8192 && ready(PACKED)).then_some(PACKED)
}

// Preflight and worker launch must select the same pinned CUDA build.
fn dflash_worker(ctx: u32, slots: u64) -> (&'static str, Option<&'static str>) {
    dflash_profile(ctx, slots, packed_profile(&repo(), ctx))
}

fn dflash_profile(
    ctx: u32,
    slots: u64,
    packed: Option<&'static str>,
) -> (&'static str, Option<&'static str>) {
    if slots == mosaic::PAGED
        && let Some(dir) = packed
    {
        return (dir, Some("--shared"));
    }
    match (ctx, slots) {
        (mosaic::LONG, mosaic::PAGED)
            if std::env::var("MOSAIC_VICTIM_MIB")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .is_some_and(|mib| mib > 0) =>
        {
            ("run-20270101-release/release-io3", Some("--shared"))
        }
        (mosaic::LONG, mosaic::PAGED)
            if std::env::var("MOSAIC_EXPERT_AIO").as_deref() == Ok("1") =>
        {
            ("run-20270101-release/release-io1", Some("--shared"))
        }
        (mosaic::LONG, mosaic::PAGED) => ("run-20270101-native/build2", Some("--shared")),
        (_, mosaic::PAGED) => ("run-20270101-prefetch/build2", Some("--paged")),
        _ => ("run-20270101-spec/build2", None),
    }
}

#[cfg(target_os = "linux")]
pub fn guarded_worker(args: &[String]) -> Result<()> {
    use rustix::fs::{Advice, fadvise};
    use rustix::process::{Pid, Signal, kill_process};
    ensure!(args.len() == 8, "Invalid worker arguments");
    let scope = fs::read_to_string("/proc/self/cgroup")?;
    ensure!(
        scope.contains("/mosaic-worker-") && scope.trim_end().ends_with(".scope"),
        "The Linux worker requires Mosaic containment"
    );
    let lease = Path::new(&args[2]);
    let parent = Path::new("/proc").join(args[3].parse::<u32>()?.to_string());
    let port = args[4].parse::<u16>()?;
    let ctx = args[5].parse::<u32>()?;
    let model = Path::new(&args[7]);
    ensure!(
        lease.exists() && parent.exists() && !model::too_hot(),
        "Worker lease expired or storage too warm"
    );
    let parts = model::parts(model)?
        .iter()
        .map(fs::File::open)
        .collect::<std::io::Result<Vec<_>>>()?;
    if let Some(slots) = args[6]
        .strip_prefix("msc-")
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|n| matches!(*n, mosaic::DFLASH | mosaic::PAGED))
    {
        use std::os::unix::process::CommandExt;
        ensure!(
            parts.len() == 2 && mosaic::Ring::new(ctx, slots).slots == slots,
            "DFlash2 requires Qwen4 Unified at 8K or 128K"
        );
        mosaic::Ring::new(ctx, slots).check(&Device::detect(), ctx)?;
        let mut cmd = Command::new(repo().join("research/qwen4-35b-a3b/spec/worker.sh"));
        cmd.env("MOSAIC_STUDIO_SESSION", "1");
        cmd.env_remove("MOSAIC_PACKED_DRAFT");
        let (build, mode) = dflash_worker(ctx, slots);
        if let Some(mode) = mode {
            cmd.arg(mode).arg(ctx.to_string());
            if matches!(build, WIDE | ELASTIC) || (ctx == 8192 && build == PACKED) {
                if build == WIDE {
                    cmd.env("MOSAIC_WIDE", "1");
                } else {
                    cmd.env_remove("MOSAIC_WIDE");
                }
                cmd.env("MOSAIC_PACKED_DRAFT", "1");
                cmd.env("MOSAIC_EXPERT_AIO", "1");
                cmd.env("MOSAIC_AUTO_CACHE", "1");
                cmd.env("MOSAIC_AUTO_WIDTH", "1");
                cmd.env_remove("MOSAIC_VICTIM_MIB");
            }
        }
        cmd.arg("serve").arg(lease).arg(&args[3]).arg(&args[4]);
        return Err(cmd.exec().into());
    }
    let mut cmd = if let Some(value) = args[6].strip_prefix("msc-") {
        let slots = value.parse::<u64>()?;
        let ring = mosaic::Ring::new(ctx, slots);
        ensure!(
            parts.len() == 2
                && ((16..=mosaic::SPEED).contains(&slots) || mosaic::file_backed(slots))
                && slots == ring.slots,
            "Invalid Mosaic placement"
        );
        let device = Device::detect();
        ring.check(&device, ctx)?;
        let mut cmd = Command::new(mosaic::runtime().join("llama-server"));
        let high = std::env::var("H2_HOST_ENVELOPE_GIB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or_default();
        let budget =
            mosaic::Ring::host_budget(&device).min((high * crate::model::GIB as f64) as u64);
        let split = slots == mosaic::BUNDLED
            && mosaic::draft_on_host(&device, budget, ring.host, mosaic::draft_bytes(ctx));
        mosaic::configure(&mut cmd, ring, split);
        cmd
    } else {
        ensure!(
            matches!(args[6].as_str(), "cpu" | "gpu"),
            "Invalid execution mode"
        );
        let binary = server();
        let mut cmd = Command::new(&binary);
        if binary.starts_with(mosaic::runtime()) {
            cmd.env("LD_LIBRARY_PATH", mosaic::runtime());
        } else if args[6] == "gpu" {
            cmd.env("LD_LIBRARY_PATH",repo().join("research/qwen4-35b-a3b/runtime-b13024/cudart-llama-b13024-bin-ubuntu-cuda-12.8-x64"));
        }
        if args[6] == "cpu" {
            cmd.args(["-ngl", "0"]).env("CUDA_VISIBLE_DEVICES", "");
        } else {
            cmd.args(["-ngl", "999", "--device", "CUDA0"]);
        }
        cmd.args(["-b", "256", "-ub", "64", "--alias", &model::alias(model)]);
        cmd
    };
    cmd.args([
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--api-key-file",
    ])
    .arg(lease)
    .args([
        "-lv",
        "4",
        "--no-webui",
        "--parallel",
        "1",
        "--ctx-size",
        &ctx.to_string(),
        "-t",
        "2",
        "--no-context-shift",
        "-m",
    ])
    .arg(model);
    let ready = PathBuf::from(std::env::var_os("H2_OUTPUT_DIR").context("Missing run directory")?)
        .join("ready");
    if let Some(home) = ready.ancestors().nth(3) {
        model::set_storage_home(home);
    }
    let mut loading = args[6].starts_with("msc-");
    let mapped = args[6]
        .strip_prefix("msc-")
        .and_then(|v| v.parse().ok())
        .is_some_and(mosaic::file_backed);
    let mut previous = mosaic::Pressure::read();
    let mut child = cmd.spawn()?;
    let mut overheated = false;
    while lease.exists() && parent.exists() {
        if model::too_hot() {
            overheated = true;
            break;
        }
        if let Some(exit) = child.try_wait()? {
            ensure!(exit.success(), "llama-server exited {exit}");
            return Ok(());
        }
        for f in &parts {
            let _ = fadvise(f, 0, None, Advice::DontNeed);
        }
        loading = loading && !ready.exists();
        if !loading {
            // A file-backed expert bank can fault in many pages on the first
            // prompt. Pace hot bursts before they trip the hard thermal stop.
            if mapped && let Some(delay) = model::storage_pause() {
                let pid = Pid::from_child(&child);
                if kill_process(pid, Signal::STOP).is_ok() {
                    let start = Instant::now();
                    while lease.exists()
                        && parent.exists()
                        && !model::too_hot()
                        && model::pace_storage()
                        && model::storage_at_limit(62000, 81000)
                        && start.elapsed() < delay
                    {
                        std::thread::sleep(Duration::from_millis(40));
                    }
                    if model::too_hot() {
                        overheated = true;
                        break;
                    }
                    kill_process(pid, Signal::CONT)?;
                }
            }
            std::thread::sleep(Duration::from_millis(if mapped { 100 } else { 400 }));
            continue;
        }
        // Pace host registration and upload only. Sweep clean model pages
        // throughout the load, including while CUDA is allocating buffers.
        let heat = model::storage_pause().unwrap_or_default();
        let slow = previous.slow_upload(ctx);
        let pid = Pid::from_child(&child);
        std::thread::sleep(Duration::from_millis(if slow { 12 } else { 50 }));
        if !ready.exists() && kill_process(pid, Signal::STOP).is_ok() {
            let delay = Duration::from_millis(if slow { 1300 } else { 550 }) + heat;
            let paused = Instant::now();
            loop {
                for f in &parts {
                    let _ = fadvise(f, 0, None, Advice::DontNeed);
                }
                if ready.exists() || !lease.exists() || !parent.exists() || model::too_hot() {
                    break;
                }
                if paused.elapsed() >= delay {
                    // Defer the next first-touch burst if the desktop is
                    // reclaiming pages. The external guard keeps running.
                    let now = mosaic::Pressure::read();
                    let busy = now.busy(previous);
                    previous = now;
                    if !busy {
                        break;
                    }
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            if model::too_hot() {
                overheated = true;
                break;
            }
            kill_process(pid, Signal::CONT)?;
        }
    }
    let _ = child.kill();
    child.wait()?;
    ensure!(
        !overheated,
        "Storage temperature limit reached. Let the drive cool before retrying."
    );
    Ok(())
}

// The worker's RAM and how much it has read from the drive. It prints nothing
// for most of a load, but these two keep moving. Linux only.
fn load_progress(dir: &Path) -> Option<(u64, u64)> {
    let samples = fs::read_to_string(dir.join("supervisor_samples.jsonl")).ok()?;
    let sample: Value = samples
        .lines()
        .rev()
        .find_map(|l| serde_json::from_str(l).ok())?;
    let mut pids = vec![sample["pid"].as_u64()?];
    let mut total = 0;
    while let Some(pid) = pids.pop() {
        let Ok(io) = fs::read_to_string(format!("/proc/{pid}/io")) else {
            continue;
        };
        total += io
            .lines()
            .find_map(|l| l.strip_prefix("read_bytes: ")?.parse::<u64>().ok())
            .unwrap_or_default();
        let children = fs::read_to_string(format!("/proc/{pid}/task/{pid}/children"));
        pids.extend(
            children
                .unwrap_or_default()
                .split_whitespace()
                .filter_map(|p| p.parse::<u64>().ok()),
        );
    }
    Some((sample["worker_rss_bytes"].as_u64()?, total))
}

fn stop_message(dir: &Path) -> String {
    let record = fs::read_to_string(dir.join("supervisor.json")).unwrap_or_default();
    let record = serde_json::from_str::<Value>(&record).unwrap_or_default();
    if let Some(why) = record["stopped_reason"].as_str() {
        return match why {
            "worker_ram_limit" => "The worker reached your RAM limit. Increase it in model setup or use a smaller model.".into(),
            "system_swapout_rate" | "system_swap_growth" | "memory_psi_full"
            | "mem_available_below_reserve" | "worker_cgroup_swap"
            | "worker_rss_over_envelope" | "host_mem_available_below_policy_floor" =>
                "Mosaic stopped to protect desktop memory. Free some RAM and retry once memory pressure settles.".into(),
            "global_free_vram_below_floor" =>
                "Mosaic stopped to protect GPU memory. Close other GPU workloads and retry.".into(),
            "wall_timeout" => "The one-hour session ended. Open the model again to continue.".into(),
            _ => format!("Mosaic stopped ({why}). See {}", dir.display()),
        };
    }
    let log = fs::read_to_string(dir.join("stderr.log")).unwrap_or_default();
    if let Some(message) = log
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix("Error: "))
    {
        return message.into();
    }
    let reason = fs::read_to_string(dir.with_extension("log")).unwrap_or_default();
    format!(
        "Mosaic stopped. {} See {}",
        reason
            .lines()
            .last()
            .unwrap_or("Reload the model to continue."),
        dir.display()
    )
}

impl Engine {
    pub fn dflash(&self) -> bool {
        self.config
            .as_ref()
            .is_some_and(|c| c.model.unified && mosaic::speculative(c.slots))
    }
    pub fn stopped(&self) -> bool {
        self.sleeping() || self.exited.get().is_some()
    }
    pub fn sleeping(&self) -> bool {
        self.config.is_some() && self._lease.is_none()
    }
    pub fn suspend(&mut self) {
        // Dropping the final lease makes the supervisor release the model.
        // Keep the profile and exit notification for a subsequent wake.
        self._lease = None;
        self.before_load = None;
        self.device = "Sleeping · Send a message to reload".into();
    }
    pub fn exit_message(&self) -> Option<&str> {
        if self.sleeping() {
            return None;
        }
        self.exited.get().map(String::as_str)
    }
    pub async fn release(self) -> Result<()> {
        if self.config.is_none() {
            return Ok(());
        }
        let done = self.exited.clone();
        drop(self); // Last lease tells the old guard to release its CPU/GPU buffers.
        for _ in 0..100 {
            if done.get().is_some() {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        bail!("Previous model is still unloading. Retry in a few seconds.")
    }
    pub fn identity(&self) -> String {
        if let Some(cfg) = &self.config {
            cfg.model.hashes.join("-")
        } else {
            format!("{} @ {}", self.name, self.url)
        }
    }
    fn request(&self, endpoint: &str) -> reqwest::RequestBuilder {
        let url = format!("{}{endpoint}", self.url);
        let req = if matches!(endpoint, "/v1/models" | "/props") {
            self.client.get(url)
        } else {
            self.client.post(url)
        };
        if self.key.is_empty() {
            req
        } else {
            req.bearer_auth(&self.key)
        }
    }
    /// Treat a connected test server as a worker Studio started.
    #[cfg(test)]
    pub fn managed(mut self, model: Model) -> Self {
        self.config = Some(Config {
            ram_limit_gib: 0,
            more_vram: false,
            backend: Default::default(),
            model,
            ctx: 8192,
            gpu: false,
            slots: 16,
        });
        self._lease = Some(Arc::new(tempfile::NamedTempFile::new().unwrap()));
        self
    }
    /// Pass another app's request to this worker.
    pub async fn forward(&self, endpoint: &str, body: &Value) -> Result<reqwest::Response> {
        let request = self.request(endpoint).json(body);
        Ok(request.timeout(Duration::from_secs(3600)).send().await?)
    }
    pub async fn connect(port: u16) -> Result<Vec<Self>> {
        ensure!(port > 0, "Enter a local server port");
        let mut engine = Self {
            url: format!("http://127.0.0.1:{port}"),
            client: local_client()?,
            key: String::new(),
            name: String::new(),
            ctx: 0,
            config: None,
            run_dir: None,
            before_load: None,
            build: String::new(),
            device: format!("Local port {port}"),
            _lease: None,
            exited: Arc::default(),
        };
        let data: Value = engine
            .request("/v1/models")
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let mut engines = vec![];
        for row in data["data"]
            .as_array()
            .context("Missing model list")?
            .iter()
            .take(128)
        {
            if let Some(name) = row["id"].as_str().filter(|s| !s.is_empty()) {
                engine.name = name.to_string();
                engines.push(engine.clone())
            }
        }
        ensure!(!engines.is_empty(), "This server has no loaded models.");
        Ok(engines)
    }
    pub fn check(model: &Model, dev: &Device, ctx: u32, gpu: bool, slots: u64) -> Result<()> {
        if dev.ram_limit_gib != 0 {
            let need = if model.unified && !crate::native::ENABLED {
                mosaic::Ring::new(ctx, slots).host * 5 / 4
            } else if model.unified {
                crate::native::launch_floor(ctx)
                    + if slots == mosaic::BUNDLED {
                        mosaic::draft_bytes(ctx)
                    } else {
                        0
                    }
            } else if gpu && dev.vram > 0 {
                model.bytes
            } else {
                model.estimate(ctx)
            };
            ensure!(
                need <= u64::from(dev.ram_limit_gib) * model::GIB,
                "Raise the worker RAM limit to at least {} GiB or choose a smaller configuration.",
                need.div_ceil(model::GIB)
            );
        }
        if crate::native::ENABLED {
            return crate::native::check(model, dev, ctx, gpu, slots);
        }
        ensure!(
            cfg!(target_os = "linux") && repo().join("scripts/mosaic_local_run.py").is_file(),
            "Local inference needs the Linux Mosaic guard."
        );
        if model.unified {
            let plan = mosaic::Ring::new(ctx, slots);
            ensure!(
                gpu && ((16..=mosaic::SPEED).contains(&slots)
                    || mosaic::speculative(slots)
                    || slots == mosaic::LOW_MEMORY)
                    && plan.slots == slots
                    && ctx <= model.limit,
                "Invalid Mosaic cache profile"
            );
            if matches!(slots, mosaic::DFLASH | mosaic::PAGED) {
                let h = repo().join("research/qwen4-35b-a3b");
                let (path, _) = dflash_worker(ctx, slots);
                ensure!(
                    model.path.canonicalize()?.parent()
                        == Some(h.join("frontier/refresh/exact93").as_path())
                        && h.join("spec/worker.sh").is_file()
                        && repo()
                            .join("artifacts/goal_loop")
                            .join(path)
                            .join("work/live.so")
                            .is_file(),
                    "DFlash2 needs the local exact93 pair and matching worker."
                );
            }
            return plan.check(dev, ctx);
        }
        ensure!(
            slots == 0 && server().is_file(),
            "Missing standard GGUF runtime."
        );
        model.check(dev, ctx, gpu)
    }
    pub async fn start(
        mut cfg: Config,
        home: &Path,
        progress: impl Fn(&str) -> Result<()>,
    ) -> Result<Self> {
        let mut dev = Device::detect_for(cfg.backend)
            .with_limit(cfg.ram_limit_gib)
            .with_more_vram(cfg.more_vram);
        cfg.backend = dev.backend;
        let msc = cfg.model.unified;
        let dflash = msc && mosaic::speculative(cfg.slots);
        let bundled = msc && cfg.slots == mosaic::BUNDLED;
        let start = Instant::now();
        let ring = mosaic::Ring::new(cfg.ctx, cfg.slots);
        while let Err(err) = Self::check(&cfg.model, &dev, cfg.ctx, cfg.gpu, cfg.slots) {
            if crate::native::ENABLED
                || !msc
                || dev.sm != "8.6"
                || dev.vram < ring.min_gpu()
                || dev.total < ring.min_host()
                || (dev.gpu_free >= ring.min_gpu() && dev.free >= ring.min_host())
                || start.elapsed().as_secs() >= 90
            {
                return Err(err);
            }
            progress(&format!(
                "Waiting for {:.1} GiB RAM and {:.1} GiB GPU",
                ring.min_host() as f64 / model::GIB as f64,
                ring.min_gpu() as f64 / model::GIB as f64
            ))?;
            tokio::time::sleep(Duration::from_secs(2)).await;
            dev = Device::detect()
                .with_limit(cfg.ram_limit_gib)
                .with_more_vram(cfg.more_vram);
        }
        if bundled {
            progress("Checking DFlash2")?;
            mosaic::verify_draft(&mosaic::draft_path())?;
        }
        if !crate::native::ENABLED
            && (!dflash || bundled)
            && (msc || server().starts_with(mosaic::runtime()))
        {
            progress("Checking runtime")?;
            mosaic::prepare_runtime()?;
        }
        ensure!(
            // Hashing blocks. Let the task that shows its progress run elsewhere.
            tokio::task::block_in_place(|| model::inspect_with_status(&cfg.model.path, &progress))?
                == cfg.model,
            "Model files changed. Reimport the model first."
        );
        if msc && !crate::native::ENABLED {
            let mut steady = 0;
            let start = Instant::now();
            let mut prev = mosaic::Pressure::read();
            loop {
                ensure!(
                    !model::too_hot(),
                    "Storage temperature limit reached. Let the drive cool before retrying."
                );
                let warm = !model::ready_to_load();
                let now = mosaic::Pressure::read();
                dev.free = now.available;
                let tight = mosaic::Ring::host_budget(&dev) < ring.host || now.busy(prev);
                prev = now;
                // Give the drive a brief head start. The worker can pace
                // uploads even if the early warning stays on continuously.
                steady = if tight || (warm && start.elapsed().as_secs() < 5) {
                    0
                } else {
                    steady + 1
                };
                if steady >= 4 {
                    dev = Device::detect()
                        .with_limit(cfg.ram_limit_gib)
                        .with_more_vram(cfg.more_vram);
                    if ring.check(&dev, cfg.ctx).is_ok() {
                        break;
                    }
                    steady = 0;
                }
                if start.elapsed().as_secs() >= 90 {
                    bail!("Memory is still busy. Free some RAM before retrying.");
                }
                progress(if warm && start.elapsed().as_secs() < 5 {
                    "Cooling drive"
                } else if tight || dev.gpu_free < ring.min_gpu() {
                    "Waiting for memory"
                } else {
                    "Checking memory"
                })?;
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
        let mut random = [0u8; 32];
        getrandom::fill(&mut random).map_err(|_| anyhow::anyhow!("No secure random source"))?;
        let key = random
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let mut lease = tempfile::NamedTempFile::new()?;
        writeln!(lease, "{key}")?;
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let dir = home
            .join("runs")
            .join(format!("{}-{port}", std::process::id()));
        fs::create_dir_all(dir.parent().unwrap())?;
        let err = dir.with_extension("log");
        let local = repo().join(".venv-cu/bin/python");
        let mut guard = if crate::native::ENABLED {
            fs::create_dir(&dir)?;
            let mut native = Command::new(std::env::current_exe()?);
            native.current_dir(&dir);
            native.env("MOSAIC_RAM_LIMIT_GIB", cfg.ram_limit_gib.to_string());
            if cfg!(windows) {
                native.env("MOSAIC_BACKEND", dev.backend.label().to_ascii_lowercase());
            }
            native
        } else {
            let mut guard = Command::new(if local.is_file() {
                local
            } else {
                PathBuf::from("python3")
            });
            guard
                .current_dir(repo())
                .args([
                    "scripts/mosaic_local_run.py",
                    "--host-cap-gib",
                    &if cfg.ram_limit_gib == 0 {
                        10
                    } else {
                        cfg.ram_limit_gib
                    }
                    .to_string(),
                    "--profile",
                    if msc && !ring.compact(&dev) {
                        "full"
                    } else {
                        "smoke"
                    },
                    "--seconds",
                    "3600",
                    "--run-dir",
                ])
                .arg(&dir)
                .arg("--")
                .arg(std::env::current_exe()?);
            guard
        };
        guard
            .arg("--guarded-worker")
            .arg(lease.path())
            .arg(std::process::id().to_string())
            .arg(port.to_string())
            .arg(cfg.ctx.to_string())
            .arg(if msc {
                format!("msc-{}", cfg.slots)
            } else if cfg.gpu {
                "gpu".into()
            } else {
                "cpu".into()
            })
            .arg(&cfg.model.path)
            .stdout(Stdio::null())
            .stderr(fs::File::create(if crate::native::ENABLED {
                dir.join("stderr.log")
            } else {
                err
            })?);
        progress("Loading")?;
        let mut child = guard.spawn()?;
        let exited = Arc::new(OnceLock::new());
        let output = dir.clone();
        let done = exited.clone();
        std::thread::spawn(move || {
            let _ = child.wait();
            let _ = done.set(stop_message(&output));
        });
        let mut engine = Self {
            url: format!("http://127.0.0.1:{port}"),
            client: local_client()?,
            key,
            name: cfg.model.name.clone(),
            ctx: cfg.ctx,
            config: Some(cfg.clone()),
            run_dir: Some(dir.clone()),
            before_load: Some(dev.clone()),
            build: String::new(),
            device: if bundled {
                format!("Mosaic · {} · DFlash2 · Greedy", dev.backend.label())
            } else if msc && cfg.slots == mosaic::LOW_MEMORY {
                format!("Mosaic · {} · Low memory", dev.gpu)
            } else if crate::native::ENABLED && cfg.gpu {
                format!("Mosaic · {}", dev.backend.label())
            } else if dflash {
                format!("Mosaic · {} · DFlash2 · Greedy", dev.gpu)
            } else if msc {
                format!(
                    "Mosaic · {} · {}×{} expert cache",
                    dev.gpu,
                    mosaic::Ring::new(cfg.ctx, cfg.slots).layers,
                    cfg.slots
                )
            } else if cfg.gpu {
                format!("{} · {}", dev.gpu, dev.driver)
            } else {
                format!("CPU · {}", std::env::consts::ARCH)
            },
            _lease: Some(Arc::new(lease)),
            exited,
        };
        let started = Instant::now();
        let mut seconds = 0;
        let mut percent = 0;
        // A load first fills RAM, then copies weights out of the files. Each
        // takes about half of the time.
        let (host, read) = if msc {
            let host = ring.estimated_host(&dev);
            (host, host + ring.estimated_device(&dev))
        } else {
            (cfg.model.bytes, cfg.model.bytes)
        };
        let load_seconds = match (msc, cfg.ctx) {
            (true, mosaic::LONG) => 600,
            (true, _) => 600,
            _ => 120,
        };
        while started.elapsed() < Duration::from_secs(load_seconds) {
            tokio::time::sleep(Duration::from_millis(250)).await;
            if started.elapsed().as_secs() > seconds {
                seconds = started.elapsed().as_secs();
                if let Some((rss, bytes)) = load_progress(&dir) {
                    let half = |n: u64, of: u64| (n * 50 / of.max(1)).min(50);
                    percent = percent.max(half(rss, host) + half(bytes, read)).min(99);
                }
                // The worker starts up before it reads any weights. Count
                // seconds there instead of holding at 0%.
                progress(&if percent > 0 {
                    format!("Loading  {percent}%")
                } else if cfg!(target_os = "linux") {
                    format!("Starting  {seconds}s")
                } else {
                    format!("Loading  {seconds}s")
                })?;
            }
            if let Some(message) = engine.exit_message() {
                bail!("{message}")
            }
            if let Ok(r) = engine
                .request("/props")
                .timeout(Duration::from_secs(1))
                .send()
                .await
                && r.status().is_success()
            {
                let props: Value = r.json().await?;
                if cfg.gpu {
                    let log = fs::read_to_string(dir.join("stderr.log")).unwrap_or_default();
                    if bundled {
                        ensure!(
                            mosaic::draft_confirmed(&log),
                            "DFlash2 didn't initialize. Choose Balanced or check {}.",
                            dir.display()
                        );
                    }
                    ensure!(
                        if msc && mosaic::file_backed(cfg.slots) {
                            // Only the target's placement counts. The draft loads second.
                            crate::native::gpu_confirmed(
                                log.split("DFlash extract_layers").next().unwrap_or(""),
                                dev.backend.label(),
                            )
                        } else if crate::native::ENABLED {
                            crate::native::gpu_confirmed(&log, dev.backend.label())
                        } else {
                            (if dflash {
                                props["build_info"] == "Mosaic DFlash2"
                                    && props["greedy"] == true
                                    && props["context"] == cfg.ctx
                            } else {
                                gpu_confirmed(&log)
                            }) && (!msc || mosaic::Ring::new(cfg.ctx, cfg.slots).confirmed(&log))
                        },
                        "GPU placement was not confirmed. Check the worker log in {}.",
                        dir.display()
                    );
                }
                if cfg.slots == mosaic::PAGED && msc {
                    let plan: Value = serde_json::from_slice(&fs::read(dir.join("storage.json"))?)?;
                    ensure!(plan["window"] == cfg.ctx, "Incorrect worker context");
                    let cache = if plan["resident"].as_bool().context("Missing cache status")? {
                        "All experts loaded"
                    } else {
                        "Disk reads"
                    };
                    engine.device = format!("Mosaic · {} · DFlash2 · {cache}", dev.gpu);
                    if let Some(bytes) = plan["moved_to_host"].as_u64().filter(|&n| n > 0) {
                        engine
                            .device
                            .push_str(&format!(" · {} moved to RAM", model::size(bytes)));
                    }
                }
                engine.build = if msc {
                    fs::write(dir.join("ready"), [])?;
                    if bundled {
                        format!("MSC Unified · DFlash2 {}", dev.backend.label())
                    } else if crate::native::ENABLED {
                        format!("MSC Unified · serial {}", dev.backend.label())
                    } else if dflash {
                        "MSC Unified · DFlash2 CUDA".into()
                    } else {
                        "MSC Unified · serial CUDA".into()
                    }
                } else {
                    props["build_info"].as_str().unwrap_or("b13024").to_owned()
                };
                return Ok(engine);
            }
        }
        bail!("Model loading timed out. See {}", dir.display())
    }
    pub(crate) async fn post(&self, endpoint: &str, body: Value) -> Result<Value> {
        let mut req = self.request(endpoint).json(&body);
        if self.ctx == mosaic::LONG && self.config.is_some() {
            req = req.timeout(Duration::from_secs(3600));
        }
        let r = req.send().await?.error_for_status()?;
        Ok(r.json().await?)
    }
    pub async fn compare(&self, progress: impl Fn(&str)) -> Result<Trial> {
        let config = self
            .config
            .clone()
            .context("A managed model is required to compare token IDs.")?;
        let mut trial = Trial {
            reference_ms: [0; 3],
            candidate_ms: [0; 3],
            matched: 0,
            first_difference: None,
            cache: false,
            config,
            device: self.device.clone(),
            build: self.build.clone(),
        };
        for (i, (math, answer)) in [("2 + 2", "4"), ("3 + 4", "7"), ("8 - 5", "3")]
            .iter()
            .enumerate()
        {
            progress(&format!("Checking answer {} of 3", i + 1));
            let text = format!("Reply with only the number. What is {math}?");
            let body = self
                .post(
                    "/apply-template",
                    json!({"messages":[{"role":"user","content":text}]}),
                )
                .await?;
            let prompt = body["prompt"].as_str().context("No prompt template")?;
            let mut runs = [Value::Null, Value::Null];
            for k in [i % 2, 1 - i % 2] {
                // Give both arms an identical warm prefix before timing the request.
                let warm=self.post("/completion",json!({"prompt":prompt,"temperature":0,"seed":42,"n_predict":1,"cache_prompt":false})).await?;
                ensure!(
                    !warm["truncated"].as_bool().unwrap_or(false),
                    "Probe truncated"
                );
                let start = Instant::now();
                let result=self.post("/completion",json!({"prompt":prompt,"temperature":0,"seed":42,"n_predict":12,"cache_prompt":k==1,"return_tokens":true})).await?;
                let ms = start.elapsed().as_millis() as u64;
                if k == 0 {
                    trial.reference_ms[i] = ms
                } else {
                    trial.candidate_ms[i] = ms
                }
                ensure!(
                    result["tokens"].as_array().is_some_and(|x| !x.is_empty())
                        && result["stop_type"].is_string()
                        && !result["truncated"].as_bool().unwrap_or(false),
                    "Worker did not return complete token evidence."
                );
                runs[k] = result;
            }
            let [a, b] = runs;
            ensure!(
                a["content"].as_str().unwrap_or("").trim() == *answer,
                "Reference missed {math}. No profile saved."
            );
            if a["tokens"] == b["tokens"]
                && a["stop_type"] == b["stop_type"]
                && a["content"] == b["content"]
            {
                trial.matched += 1
            } else if trial.first_difference.is_none() {
                trial.first_difference = Some(i + 1)
            }
        }
        trial.cache =
            trial.matched == 3 && median(trial.candidate_ms) * 10 < median(trial.reference_ms) * 9;
        Ok(trial)
    }
    pub async fn stream(
        &self,
        messages: Vec<Value>,
        cache: bool,
        tools: Option<Value>,
        mut emit: impl FnMut(String),
    ) -> Result<(String, Stats)> {
        let max_tokens = if self.ctx == 0 {
            4096
        } else {
            (self.ctx / 2).clamp(512, 8192)
        };
        let mut body = json!({"model":self.name,"messages":messages,"temperature":0.2,"max_tokens":max_tokens,"stream":true,"stream_options":{"include_usage":true}});
        if self.dflash() {
            body["temperature"] = json!(0);
        }
        if self.config.as_ref().is_some_and(|c| c.model.unified) {
            body["chat_template_kwargs"] = json!({"enable_thinking":false});
            body["cache_prompt"] = json!(false);
        } else if self.config.is_some() {
            body["cache_prompt"] = json!(cache);
        }
        // The packaged worker supports constrained generation in the same
        // session. The research worker relies on strict local parsing instead.
        if let Some(schema) = tools
            && !self
                .config
                .as_ref()
                .is_some_and(|c| matches!(c.slots, mosaic::DFLASH | mosaic::PAGED))
        {
            body["response_format"] = json!({"type":"json_schema","json_schema":{"name":"step","strict":true,"schema":schema}});
        }
        let start = Instant::now();
        let mut stats = Stats::default();
        let mut request = self.request("/v1/chat/completions").json(&body);
        if self.config.as_ref().is_some_and(|cfg| cfg.model.unified) {
            // Prefill and paced file-backed generation can take longer
            // than three minutes even while tokens continue to arrive.
            request = request.timeout(Duration::from_secs(3600));
        }
        let mut r = request.send().await?;
        if !r.status().is_success() {
            let status = r.status();
            let message = r.json::<Value>().await.unwrap_or_default();
            bail!(
                "{status} · {}",
                message["error"]["message"]
                    .as_str()
                    .unwrap_or("The local server rejected this request.")
                    .chars()
                    .take(400)
                    .collect::<String>()
            );
        }
        let mut bytes = vec![];
        let mut out = String::new();
        let mut finish = None;
        while let Some(chunk) = r.chunk().await? {
            bytes.extend_from_slice(&chunk);
            ensure!(bytes.len() < 1024 * 1024, "Oversized stream frame");
            while let Some(end) = bytes.iter().position(|&c| c == b'\n') {
                let line = bytes.drain(..=end).collect::<Vec<_>>();
                let Some(data) = std::str::from_utf8(&line)?.trim().strip_prefix("data:") else {
                    continue;
                };
                if data.trim() == "[DONE]" {
                    stats.limited = finish.as_deref() == Some("length");
                    ensure!(
                        stats.limited || finish.as_deref() == Some("stop"),
                        "The model stopped before finishing. Continue in this thread."
                    );
                    ensure!(
                        !out.trim().is_empty()
                            || stats.limited && body.get("response_format").is_some(),
                        "The model returned no text. Try a shorter request."
                    );
                    stats.elapsed_ms = start.elapsed().as_millis() as u64;
                    return Ok((out, stats));
                }
                let item: Value = serde_json::from_str(data)?;
                ensure!(
                    item.get("error").is_none(),
                    "Local server returned a stream error"
                );
                if let Some(rate) = item["timings"]["predicted_per_second"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.)
                {
                    stats.decode_tps = Some(rate);
                }
                if let Some(n) = item["usage"]["total_tokens"].as_u64() {
                    stats.total = n;
                }
                if let Some(n) = item["usage"]["completion_tokens"].as_u64() {
                    stats.completion = n;
                }
                if let Some(s) = item["choices"][0]["finish_reason"].as_str() {
                    finish = Some(s.to_string());
                }
                if let Some(s) = item["choices"][0]["delta"]["content"].as_str() {
                    ensure!(out.len() + s.len() <= 1024 * 1024, "Reply too large");
                    if !s.is_empty() {
                        stats
                            .first_ms
                            .get_or_insert_with(|| start.elapsed().as_millis() as u64);
                        out.push_str(s);
                        emit(s.to_string());
                    }
                }
            }
        }
        bail!("The local server disconnected before the end of the reply.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn cached_draft_requires_local_runtime_and_honors_ram_limit() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let h = root.join("research/qwen4-35b-a3b");
        let a = root.join("artifacts/goal_loop");
        let model = Model {
            unified: true,
            path: h.join("frontier/refresh/exact93/model.gguf"),
            ..Model::default()
        };
        let mut dev = Device {
            free: 20 * model::GIB,
            gpu_free: 11 * model::GIB,
            sm: "8.6".into(),
            ..Device::default()
        };
        let touch = |p: PathBuf| {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, []).unwrap();
        };
        for file in [
            "spec/worker.sh",
            "spec/worker.py",
            "budget45/build/df120/draft.so",
            "frontier/refresh/draft/model.safetensors",
            "budget45/build/df120/libggml-cuda.so.1",
        ] {
            touch(h.join(file));
        }
        touch(root.join(".venv/bin/python"));
        touch(a.join("run-20261231-ora/prior/profiles.json"));
        for slots in [mosaic::PAGED, mosaic::DFLASH] {
            let dir = a.join(dflash_profile(8192, slots, None).0);
            touch(dir.join("build.json"));
            touch(dir.join("work/live.so"));
        }
        assert_eq!(
            cached_draft_in(root, &model, &dev, 8192),
            Some(mosaic::DFLASH)
        );
        dev.ram_limit_gib = 4;
        assert_eq!(cached_draft_in(root, &model, &dev, 8192), None);
        touch(a.join("run-20270101-spec128/gpu/work/libggml-cuda.so.1"));
        assert_eq!(
            cached_draft_in(root, &model, &dev, 8192),
            Some(mosaic::PAGED)
        );
        assert_eq!(cached_draft_in(root, &model, &dev, 16384), None);
        touch(a.join("run-20270101-release/release-io1/build.json"));
        touch(a.join("run-20270101-release/release-io1/work/live.so"));
        touch(a.join("run-20270101-native/gpu1/work/libggml-cuda.so.1"));
        assert_eq!(packed_profile(root, 8192), None);
        touch(a.join("run-20270102-cache-lab/q8build/draft.so"));
        if std::env::var("MOSAIC_PACKED_DRAFT").as_deref() != Ok("0")
            && std::env::var("MOSAIC_EXPERT_AIO").as_deref() != Ok("0")
        {
            assert_eq!(packed_profile(root, 8192), Some(PACKED));
            assert_eq!(packed_profile(root, mosaic::LONG), None);
            touch(a.join(ELASTIC).join("build.json"));
            assert_eq!(packed_profile(root, 8192), Some(PACKED));
            touch(a.join(ELASTIC).join("work/live.so"));
            if std::env::var("MOSAIC_PREFETCH").as_deref() != Ok("1") {
                assert_eq!(packed_profile(root, 8192), Some(ELASTIC));
                if std::env::var_os("MOSAIC_VICTIM_MIB").is_none() {
                    assert_eq!(packed_profile(root, mosaic::LONG), Some(ELASTIC));
                    for ctx in [16384, 65536, mosaic::LONG] {
                        assert_eq!(cached_draft_in(root, &model, &dev, ctx), Some(mosaic::PAGED));
                    }
                }
            }
            if std::env::var("MOSAIC_WIDE").as_deref() != Ok("0") {
                touch(a.join(WIDE).join("build.json"));
                touch(a.join(WIDE).join("work/live.so"));
                assert_ne!(packed_profile(root, 8192), Some(WIDE));
                touch(a.join(WIDE).join("work/libggml-cuda.so.1"));
                assert_eq!(packed_profile(root, 8192), Some(WIDE));
            }
            assert_eq!(
                cached_draft_in(root, &model, &dev.clone().with_limit(0), 8192),
                Some(mosaic::PAGED)
            );
        }
        dev.ram_limit_gib = 2;
        assert_eq!(cached_draft_in(root, &model, &dev, 8192), None);
    }
    #[test]
    fn packed_draft_only_changes_the_paged_worker() {
        assert_eq!(dflash_profile(8192, mosaic::DFLASH, Some(ELASTIC)).1, None);
        assert_eq!(dflash_profile(8192, mosaic::PAGED, None).1, Some("--paged"));
        assert_eq!(
            dflash_profile(8192, mosaic::PAGED, Some(PACKED)),
            (PACKED, Some("--shared"))
        );
        assert_eq!(
            dflash_profile(mosaic::LONG, mosaic::PAGED, Some(ELASTIC)),
            (ELASTIC, Some("--shared"))
        );
    }

    #[tokio::test]
    async fn sleeping_releases_the_lease_and_keeps_the_profile() {
        let lease = tempfile::NamedTempFile::new().unwrap();
        let path = lease.path().to_owned();
        let cfg = Config {
            ram_limit_gib: 0,
            more_vram: false,
            backend: Default::default(),
            model: Model {
                unified: true,
                ..Model::default()
            },
            ctx: 8192,
            gpu: true,
            slots: mosaic::BALANCED,
        };
        let mut engine = Engine {
            client: local_client().unwrap(),
            url: String::new(),
            key: String::new(),
            name: String::new(),
            ctx: cfg.ctx,
            config: Some(cfg.clone()),
            run_dir: None,
            before_load: Some(Device::default()),
            build: String::new(),
            device: String::new(),
            _lease: Some(Arc::new(lease)),
            exited: Arc::default(),
        };
        assert!(!engine.stopped());
        engine.suspend();
        assert!(!path.exists());
        assert!(engine.sleeping() && engine.stopped());
        assert!(engine.before_load.is_none());
        assert_eq!(engine.config.as_ref(), Some(&cfg));
        engine.exited.set("Intentional exit".into()).unwrap();
        assert_eq!(engine.exit_message(), None);
        engine.release().await.unwrap();
    }
    #[test]
    fn explains_memory_and_thermal_stops() {
        let run = tempfile::tempdir().unwrap();
        let dir = run.path();
        fs::write(
            dir.join("stderr.log"),
            "Error: Storage temperature limit reached.",
        )
        .unwrap();
        assert!(stop_message(dir).contains("temperature"));
        for why in [
            "memory_psi_full",
            "mem_available_below_reserve",
            "worker_cgroup_swap",
        ] {
            fs::write(
                dir.join("supervisor.json"),
                json!({"stopped_reason":why}).to_string(),
            )
            .unwrap();
            assert!(stop_message(dir).contains("desktop memory"));
        }
    }
    #[test]
    fn offload_log_alone_is_not_gpu_evidence() {
        let label = "load_tensors: offloaded 25/25 layers to GPU";
        assert!(!gpu_confirmed(label));
        assert!(!gpu_confirmed(&format!(
            "{label}\nCUDA0 model buffer size = 0.00 MiB"
        )));
        assert!(gpu_confirmed(&format!(
            "{label}\nCUDA0 model buffer size = 373.73 MiB"
        )));
    }
    fn mock(stream: &'static str) -> u16 {
        let sock = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = sock.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for body in [r#"{"data":[{"id":"test"}]}"#, stream] {
                let (mut c, _) = sock.accept().unwrap();
                let mut req = [0; 4096];
                let _ = c.read(&mut req).unwrap();
                write!(
                    c,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                for part in body.as_bytes().chunks(3) {
                    c.write_all(part).unwrap()
                }
            }
        });
        port
    }
    #[tokio::test]
    async fn length_stop_preserves_text_instead_of_discarding_the_turn() {
        let port = mock(
            "data: {\"choices\":[{\"delta\":{\"content\":\"part 1\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
        );
        let (reply, stats) = Engine::connect(port).await.unwrap()[0]
            .stream(vec![], false, None, |_| {})
            .await
            .unwrap();
        assert_eq!(reply, "part 1");
        assert!(stats.limited);
    }
    #[tokio::test]
    async fn streams_unicode_and_rejects_incomplete_replies() {
        let port = mock(
            "data: {\"choices\":[{\"delta\":{\"content\":\"café\"},\"finish_reason\":\"stop\"}],\"timings\":{\"predicted_per_second\":55.25}}\r\n\r\ndata: [DONE]\n\n",
        );
        let e = Engine::connect(port).await.unwrap().remove(0);
        assert_eq!(e.name, "test");
        let mut got = String::new();
        let (_, stats) = e
            .stream(vec![], false, None, |s| got.push_str(&s))
            .await
            .unwrap();
        assert_eq!(got, "café");
        assert_eq!(stats.decode_tps, Some(55.25));
        let port = mock("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n");
        assert!(
            Engine::connect(port).await.unwrap()[0]
                .stream(vec![], false, None, |_| {})
                .await
                .is_err()
        )
    }
}
