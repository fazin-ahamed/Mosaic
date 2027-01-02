#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

mod app;
mod benchmark;
mod book;
mod engine;
mod hub;
mod model;
mod mosaic;
mod native;
mod tools;
mod update;
use anyhow::{Context, Result};
use serde_json::json;

// A packaged app keeps its runtime next to the executable. Cargo builds
// launched from target/{debug,release} use the source directory instead.
fn studio_dir() -> std::path::PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && dir.join("runtime").is_dir()
    {
        return dir.to_owned();
    }
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn main() {
    if let Err(error) = run() {
        // Workers and command-line checks report to their caller. Only the
        // desktop app needs a dialog.
        if std::env::args().nth(1).is_some_and(|a| a.starts_with("--")) {
            eprintln!("Error: {error:?}");
        } else {
            app::window::report(&error);
        }
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let backend = native::override_backend()?.unwrap_or_default();
    let args = std::env::args().collect::<Vec<_>>();
    if args.get(1).map(String::as_str) == Some("--check-dflash") {
        mosaic::verify_draft(&mosaic::draft_path())?;
        println!("Verified {}", mosaic::DRAFT_FILE);
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    if args.get(1).map(String::as_str) == Some("--guarded-worker") {
        return engine::guarded_worker(&args);
    }
    #[cfg(any(windows, target_os = "macos"))]
    if args.get(1).map(String::as_str) == Some("--guarded-worker") {
        return native::worker(&args);
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let home = std::path::absolute(
        std::env::var_os("MOSAIC_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| dirs::data_local_dir().map(|p| p.join("MosaicStudio")))
            .context("Set MOSAIC_HOME to a writable data folder")?,
    )?;
    std::fs::create_dir_all(&home)?;
    model::set_storage_home(&home);
    if matches!(
        args.get(1).map(String::as_str),
        Some("--inspect" | "--smoke" | "--benchmark" | "--qualify-128k")
    ) {
        // The supervised worker starts in the repository root. Resolve paths
        // against the caller's directory before handing them to the worker.
        let path = std::path::absolute(args.get(2).context("Choose a GGUF file")?)?;
        let m = model::inspect(&path, |_, _| Ok(()))?;
        if args[1] == "--qualify-128k" {
            anyhow::ensure!(
                m.unified && native::ENABLED,
                "Expected a native Unified build."
            );
            let input = std::fs::read_to_string(args.get(3).context("Use studio/qualify.py")?)?;
            let cfg = engine::Config {
                ram_limit_gib: 0,
                more_vram: false,
                backend,
                model: m,
                ctx: mosaic::LONG,
                gpu: true,
                slots: mosaic::BALANCED,
            };
            let engine = rt.block_on(engine::Engine::start(cfg, &home, |_| Ok(())))?;
            return rt.block_on(benchmark::qualify(engine, &input));
        }
        println!("{}", serde_json::to_string_pretty(&m)?);
        if args[1] != "--inspect" {
            let dflash = args.iter().any(|a| a == "--dflash");
            let long = args.iter().any(|a| a == "--128k");
            let low_ram = args.iter().any(|a| a == "--low-ram");
            let ram_limit_gib = args
                .iter()
                .position(|a| a == "--ram-gib")
                .map(|i| {
                    args.get(i + 1)
                        .context("Supply a RAM limit in GiB")?
                        .parse::<u32>()
                        .context("Expected whole GiB")
                })
                .transpose()?
                .unwrap_or(0);
            anyhow::ensure!(
                !low_ram
                    || (cfg!(target_os = "linux")
                        && m.unified
                        && !dflash
                        && !args.iter().any(|a| a == "--speed")),
                "Use --low-ram with Linux Unified alone."
            );
            let paged = args.iter().any(|a| a == "--paged");
            let research = paged || args.iter().any(|a| a == "--research");
            let bundled = args.iter().any(|a| a == "--bundled");
            anyhow::ensure!(
                !bundled || (dflash && !research),
                "Use --bundled with --dflash alone."
            );
            let window = if long { mosaic::LONG } else { 8192 };
            let automatic = if dflash && !research && !bundled {
                engine::cached_draft(
                    &m,
                    &model::Device::detect().with_limit(ram_limit_gib),
                    window,
                )
            } else {
                None
            };
            anyhow::ensure!(
                !research || (dflash && cfg!(target_os = "linux")),
                "The research worker requires --dflash on Linux."
            );
            anyhow::ensure!(!long || m.unified, "128K requires the Unified pair.");
            anyhow::ensure!(
                !dflash || (m.unified && !args.iter().any(|a| a == "--speed")),
                "Use --dflash with Qwen4 Unified. Choose either --speed or --dflash."
            );
            rt.block_on(smoke(
                m,
                &home,
                args.iter().any(|a| a == "--gpu"),
                args[1] == "--benchmark",
                if low_ram {
                    mosaic::LOW_MEMORY
                } else if dflash && !research {
                    automatic.unwrap_or(mosaic::BUNDLED)
                } else if paged || (long && dflash) {
                    mosaic::PAGED
                } else if dflash {
                    mosaic::DFLASH
                } else if args.iter().any(|a| a == "--speed") {
                    mosaic::SPEED
                } else {
                    mosaic::BALANCED
                },
                window,
                ram_limit_gib,
            ))?;
        }
        return Ok(());
    }
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(home.join("library.lock"))?;
    lock.try_lock().map_err(|e| {
        anyhow::anyhow!(
            "Mosaic is already running, or its library can't be opened for writing. {e}"
        )
    })?;
    let book = book::Book::open(&home).with_context(|| {
        format!(
            "Your library at {} could not be read",
            home.join("library.json").display()
        )
    })?;
    app::window::launch(rt.handle().clone(), home, book)
}

async fn smoke(
    model: model::Model,
    home: &std::path::Path,
    gpu: bool,
    benchmark: bool,
    slots: u64,
    window: u32,
    ram_limit_gib: u32,
) -> Result<()> {
    let unified = model.unified;
    anyhow::ensure!(
        !benchmark || unified,
        "This benchmark requires Qwen4 35B A3B Unified."
    );
    let cfg = engine::Config {
        ram_limit_gib,
        more_vram: std::env::args().any(|a| a == "--more-vram"),
        backend: native::override_backend()?.unwrap_or_default(),
        model,
        ctx: if unified { window } else { 4096 },
        gpu: gpu || unified,
        slots: if unified { slots } else { 0 },
    };
    let engine = engine::Engine::start(cfg, home, |s| {
        println!("{s}");
        Ok(())
    })
    .await?;
    if benchmark {
        return benchmark::run(engine).await;
    }
    let cache = if unified {
        println!("{} · {}", engine.device, engine.build);
        false
    } else {
        let trial = engine.compare(|s| println!("{s}")).await?;
        println!("{}", serde_json::to_string_pretty(&trial)?);
        trial.cache
    };
    let message = json!({"role":"user","content":"Reply with just the number. What is 6 + 3?"});
    let (answer, stats) = engine
        .stream(vec![message], cache, None, |s| print!("{s}"))
        .await?;
    println!(
        " ({} tokens including prompt, {} ms)",
        stats.total, stats.elapsed_ms
    );
    anyhow::ensure!(answer.trim() == "9", "Unexpected answer");
    if mosaic::speculative(slots) {
        return benchmark::smoke_draft(engine).await;
    }
    engine.release().await
}
