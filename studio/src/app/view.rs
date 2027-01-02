//! Read-only snapshots for the interface. Nothing here changes state.
use super::*;
use crate::{
    model::GIB,
    mosaic::{self, BUNDLED, DFLASH, LOW_MEMORY, PAGED, Ring},
    update::Phase,
};
use planner::Bank;

fn title(m: &Model) -> &str {
    if m.unified { "Qwen4 35B A3B" } else { &m.name }
}
fn model_id(m: &Model) -> String {
    m.path.to_string_lossy().into_owned()
}
fn mode(t: &Thread) -> &'static str {
    if !t.agent {
        "chat"
    } else if t.rules == Rules::full() {
        "full"
    } else if t.rules == Rules::read_only() {
        "read"
    } else if t.rules == Rules::default() {
        "ask"
    } else {
        "custom"
    }
}
fn folder_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}
fn percent(label: &str) -> Option<u8> {
    let (head, _) = label.split_once('%')?;
    let digits = head.trim_start_matches(|c: char| !c.is_ascii_digit());
    digits.parse().ok().filter(|n| *n <= 100)
}
fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}
// These modes map experts from the files, so a reply can wait for the drive.
fn reads_disk(slots: u64) -> bool {
    !native::ENABLED && matches!(slots, BUNDLED | LOW_MEMORY)
}
fn mode_name(slots: u64) -> &'static str {
    match slots {
        LOW_MEMORY => "Low RAM",
        mosaic::SPEED => "Speed",
        slots if mosaic::speculative(slots) => "DFlash2",
        _ => "Balanced",
    }
}
fn bank(kind: &str, b: Bank) -> Value {
    json!({
        "kind": kind, "base": b.base, "context": b.context, "need": b.need(),
        "budget": b.budget, "over": b.over(),
    })
}

impl Studio {
    pub(super) fn snapshot(&self) -> Value {
        let engine = self.engine.as_ref();
        let loaded = engine
            .filter(|e| !e.stopped())
            .and_then(|e| e.config.as_ref());
        let d = &self.device;
        json!({
            "version": update::VERSION,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "home": self.home,
            "prefs": {
                "theme": self.book.theme,
                "no_motion": self.book.no_motion,
                "folded": self.book.folded,
                "ram_limit_gib": self.book.ram_limit_gib,
                "more_vram": self.book.more_vram,
                "backend": self.book.windows_backend,
                "forced_backend": native::override_backend().ok().flatten().map(WindowsBackend::label),
                "updates": !self.book.updates.disabled,
                "pacing": model::pace_storage(),
            },
            "device": {
                "checked": d.total > 0,
                "total": d.total, "free": d.free, "gpu": d.gpu,
                "adapter": if d.adapter.is_empty() { &d.gpu } else { &d.adapter },
                "auto_ram": d.clone().with_limit(0).ram_cap(),
                "vram": d.vram, "gpu_free": d.gpu_free, "driver": d.driver,
                "backend": d.backend.label(),
            },
            "native": native::ENABLED,
            "models": self.book.models.iter().map(|m| json!({
                "id": model_id(m), "title": title(m), "quant": m.quant, "files": m.files,
                "bytes": m.bytes, "arch": m.arch, "unified": m.unified, "limit": m.limit,
                "loaded": loaded.is_some_and(|c| c.model == *m),
            })).collect::<Vec<_>>(),
            "threads": self.book.threads.iter().map(|t| json!({
                "id": t.id, "title": t.title(), "updated": t.updated, "rev": t.rev,
                "project": t.project, "project_name": t.project.as_deref().map(folder_name),
                "waiting": t.waiting(),
                "hidden": t.turns.is_empty() && t.draft.is_empty() && t.project.is_none(),
            })).collect::<Vec<_>>(),
            "engine": engine.map(|e| json!({
                "name": e.config.as_ref().map_or(e.name.as_str(), |c| title(&c.model)),
                "device": e.device, "build": e.build, "ctx": e.ctx,
                "model": e.config.as_ref().map(|c| model_id(&c.model)),
                "external": e.config.is_none(), "sleeping": e.sleeping(),
                "log": e.run_dir.is_some(),
                "mode": e.config.as_ref().filter(|c| c.model.unified).map(|c| mode_name(c.slots)),
                "slow": e.config.as_ref().is_some_and(|c| c.model.unified && reads_disk(c.slots)),
            })),
            "job": self.job.as_ref().map(|j| json!({
                "label": j.label, "kind": j.kind, "thread": j.thread,
                "percent": percent(&j.label),
            })),
            "busy": self.busy(),
            "queue": self.queue.iter().map(|(id, text)| json!({"thread": id, "text": text}))
                .collect::<Vec<_>>(),
            "servers": self.servers.iter().map(|e| json!({"name": e.name, "device": e.device}))
                .collect::<Vec<_>>(),
            "remote": self.remote.iter().map(|d| json!({
                "repo": d.repo, "revision": d.revision, "name": d.files[0].0,
                "files": d.files.len(), "bytes": d.bytes(),
                "owned": self.book.models.iter().any(|m| d.matches(m)),
            })).collect::<Vec<_>>(),
            "trials": self.book.trials.iter().map(|t| json!({
                "model": title(&t.config.model), "device": t.device, "build": t.build,
                "ctx": t.config.ctx, "matched": t.matched, "cache": t.cache,
                "original": crate::engine::median(t.reference_ms),
                "cached": crate::engine::median(t.candidate_ms),
            })).collect::<Vec<_>>(),
            "updates": self.update_view(),
            "api": self.api_view(),
            "warm": self.warm_disk && (self.job.is_some() || loaded.is_some()),
            "starter": self.starter.is_some(),
            "local_qwen4": self.local_qwen4.is_some()
                && !self.book.models.iter().any(|m| m.unified),
        })
    }
    fn update_view(&self) -> Value {
        let (phase, pct, message) = match &self.updates.phase {
            Phase::Idle => ("idle", 0, None),
            Phase::Checking => ("checking", 0, None),
            Phase::Current => ("current", 0, None),
            Phase::Available => ("available", 0, None),
            Phase::Downloading(n) => ("downloading", *n, None),
            Phase::Ready(_) => ("ready", 100, None),
            Phase::Installing => ("installing", 100, None),
            Phase::Installed => ("installed", 100, None),
            Phase::Failed(text) => ("failed", 0, Some(text)),
        };
        let release = self.updates.release.as_ref();
        json!({
            "phase": phase, "percent": pct, "message": message,
            "tag": release.map(|r| &r.tag), "size": release.map(|r| r.size),
            "image": release.is_some_and(|r| r.name.ends_with(".AppImage")),
            "replaces": update::running_image().is_some(),
        })
    }
    pub(super) fn thread_view(&self, id: u64) -> Result<Value> {
        let t = self
            .book
            .threads
            .iter()
            .find(|t| t.id == id)
            .context("This chat no longer exists.")?;
        let ctx = self
            .engine
            .as_ref()
            .filter(|e| e.identity() == t.identity)
            .map_or(0, |e| e.ctx);
        let folder = t.project.is_some();
        let tools = ["read", "list", "write", "tests", "calculate"]
            .iter()
            .filter(|tool| t.agent && t.rules.policy(tool, folder) != Policy::Off)
            .count();
        Ok(json!({
            "id": t.id, "rev": t.rev, "title": t.title(), "agent": t.agent, "mode": mode(t),
            "rules": t.rules, "project": t.project,
            "project_name": t.project.as_deref().map(folder_name),
            "tools": tools,
            "draft": t.draft, "usage": t.usage, "ctx": ctx, "waiting": t.waiting(),
            "turns": t.turns,
        }))
    }

    pub(super) fn setup_view(&self, id: &str, choice: Option<Choice>) -> Result<Value> {
        let m = self.model(id)?;
        let c = self.settle(m, choice.unwrap_or_else(|| self.default_choice(m)));
        let plan = self.plan(m, c);
        let dev = self.setup_device();
        let cfg = self.config(m, c);
        let issue = Engine::check(m, &dev, c.ctx, c.gpu, plan.slots).err();
        let loaded = self
            .engine
            .as_ref()
            .filter(|e| !e.stopped())
            .and_then(|e| e.config.as_ref());
        let same = loaded == Some(&cfg);
        let over = plan.over();
        let drafts = m.unified && crate::engine::has_draft_worker(c.ctx);
        let (status, headline) = if same {
            ("loaded", "Loaded".to_owned())
        } else if !self.device_ready() {
            ("checking", "Checking this computer".into())
        } else if !native::ENABLED && m.unified && self.device.sm != "8.6" {
            ("issue", "Needs a compatible NVIDIA GPU".into())
        } else if over {
            let (b, kind) = match plan.gpu.filter(|b| b.over()) {
                Some(gpu) => (gpu, "GPU memory"),
                None => (plan.ram, "RAM"),
            };
            let short = if m.unified && !native::ENABLED && kind == "GPU memory" {
                Ring::new(c.ctx, plan.slots)
                    .min_gpu()
                    .saturating_sub(dev.gpu_free)
            } else {
                b.need() - b.budget
            };
            ("over", format!("Short by {} of {kind}", gib(short)))
        } else if issue.is_some() {
            ("issue", "Can't start yet".into())
        } else {
            ("fits", "Ready to load".into())
        };
        let contexts = [2048, 4096, 8192, 16384, 32768, 65536, mosaic::LONG]
            .into_iter()
            .filter(|&n| n <= m.limit && if m.unified { n >= 8192 } else { n <= 65536 })
            .collect::<Vec<_>>();
        let goals = [
            (Goal::Balanced, "Balanced"),
            (Goal::Speed, "Speed"),
            (
                Goal::Desktop,
                if m.unified { "Low RAM" } else { "Keep apps open" },
            ),
            (Goal::DFlash, "DFlash2"),
        ]
        .into_iter()
        .filter(|(g, _)| {
            !(native::ENABLED && m.unified && !matches!(g, Goal::Balanced | Goal::DFlash)
                || *g == Goal::DFlash && !drafts
                || m.unified && c.ctx == mosaic::LONG && *g == Goal::Speed)
        })
        .map(|(g, label)| {
            json!({"id": g, "label": label, "hint": Self::goal_hint(m, Choice { goal: g, ..c })})
        })
        .collect::<Vec<_>>();
        let saved = self.book.trials.iter().any(|t| t.config == cfg);
        let max = (dev.total / GIB)
            .saturating_sub(if native::ENABLED { 2 } else { 10 })
            .max(2);
        let cap = self.book.ram_limit_gib;
        let action = if same {
            "Open chat"
        } else if loaded.is_some_and(|l| l.model == *m) {
            "Reload"
        } else {
            "Load"
        };
        // Contexts where DFlash2 has a verifier that keeps its experts in memory.
        let slow = m.unified && reads_disk(plan.slots);
        let quick = contexts
            .iter()
            .filter(|&&n| {
                slow && c.goal == Goal::DFlash && crate::engine::cached_draft(m, &dev, n).is_some()
            })
            .collect::<Vec<_>>();
        let files = model::parts(&m.path)
            .unwrap_or_default()
            .iter()
            .zip(m.hashes.iter().map(Some).chain(std::iter::repeat(None)))
            .map(|(path, hash)| {
                json!({
                    "name": folder_name(path), "hash": hash,
                    "bytes": path.metadata().ok().filter(|v| v.is_file()).map(|v| v.len()),
                })
            })
            .collect::<Vec<_>>();
        let mut banks = vec![];
        if let Some(gpu) = plan.gpu {
            banks.push(bank("gpu", gpu));
        }
        banks.push(bank("ram", plan.ram));
        Ok(json!({
            "id": id, "choice": c, "status": status, "headline": headline,
            "issue": issue.map(|e| e.to_string()),
            "contexts": contexts, "goals": goals, "banks": banks,
            "about": self.estimate_note(m, c, &plan),
            "engine": self.engine_label(m, c, &plan),
            "detail": self.engine_detail(m, c, &plan),
            "notes": self.notes(m, c, &plan),
            "total": dev.total, "free": dev.free, "vram": dev.vram, "gpu_free": dev.gpu_free,
            "slow": slow, "quick": quick,
            "ram": {
                "limit": cap, "max": max,
                "auto": dev.clone().with_limit(0).ram_cap(),
                "effective": dev.ram_cap(),
            },
            // Only the local DFlash2 worker has two sizes, and the larger one needs 9.5 GiB free.
            "more_vram": (m.unified && plan.slots == PAGED && dev.gpu_free >= 19 * GIB / 2)
                .then_some(self.book.more_vram),
            "manual": !m.unified && !self.device.gpu.is_empty(),
            "saved": saved, "can_check": !m.unified && issue_free(m, &dev, c, plan.slots),
            "action": action, "folder": m.path.parent(), "files": files,
        }))
    }
    fn device_ready(&self) -> bool {
        self.device.total > 0 && !(cfg!(windows) && self.device.backend == WindowsBackend::Auto)
    }
    fn goal_hint(m: &Model, c: Choice) -> &'static str {
        match c.goal {
            Goal::Balanced if m.unified && native::ENABLED => "Loads weights as needed",
            Goal::Balanced if m.unified => "Keeps busy experts on the GPU",
            Goal::Balanced => "Uses the GPU when there is room",
            Goal::Speed if m.unified => "Larger expert cache, more RAM",
            Goal::Speed => "Uses the GPU first",
            Goal::Desktop if m.unified => "Reads experts from the drive, slower",
            Goal::Desktop => "Runs on the CPU",
            Goal::DFlash => "Drafts ahead. Replies can differ from Balanced",
        }
    }
    fn engine_label(&self, m: &Model, c: Choice, plan: &Plan) -> String {
        let label = self.device.backend.label();
        if m.unified && mosaic::speculative(plan.slots) {
            format!("Mosaic {label} with DFlash2")
        } else if m.unified {
            format!("Mosaic {label}")
        } else if c.gpu {
            format!("Standard GGUF on {label}")
        } else {
            "Standard GGUF on CPU".into()
        }
    }
    fn engine_detail(&self, m: &Model, c: Choice, plan: &Plan) -> String {
        if !m.unified {
            return "On first load, Mosaic answers three short questions with and without prompt caching. Caching stays on only if the tokens, text and stop reasons all match and it is faster.".into();
        }
        match plan.slots {
            slots if mosaic::speculative(slots) => "Every step uses the full target vocabulary and all eight selected experts. Sampling and prompt caching are off.".into(),
            LOW_MEMORY => "The CPU reads mapped experts as needed. No expert bank is pinned in system RAM.".into(),
            _ if native::ENABLED => "The worker maps your original files and reads lookup rows on demand. Drafting is off.".into(),
            slots => format!(
                "{} layers with {slots} expert slots each. Frequently used experts stay on the GPU. Drafting is off.",
                Ring::new(c.ctx, slots).layers
            ),
        }
    }
    fn notes(&self, m: &Model, c: Choice, plan: &Plan) -> Vec<&'static str> {
        let mut notes = vec![];
        if m.unified && plan.slots == PAGED {
            notes.push("Spare RAM caches experts to free GPU memory. Your RAM limit still applies. Some weights load from disk on demand, which can slow replies.");
        }
        if m.unified && mosaic::window(c.ctx, plan.slots) != c.ctx {
            notes.push("This size loads the 128K window, which uses the same memory as 128K.");
        }
        if m.unified && c.goal == Goal::DFlash {
            notes.push("DFlash2 replies are greedy and can differ from Balanced.");
        }
        notes
    }
    fn estimate_note(&self, m: &Model, c: Choice, plan: &Plan) -> String {
        if !m.unified {
            return if plan.gpu.is_some() {
                "GPU use covers the weights, an FP16 context and 768 MiB of overhead. RAM shows the file size as a cautious loading estimate."
            } else {
                "Covers the weights, an FP16 context and 768 MiB of worker overhead."
            }
            .into();
        }
        match plan.slots {
            BUNDLED => "Includes the DFlash2 draft model. Mapped weights can use more memory as you chat.".into(),
            LOW_MEMORY => "This is the minimum to launch. The system may keep more pages in cache, up to your limit.".into(),
            _ if native::ENABLED => "This is the minimum to start. Use can grow as you chat. Mosaic stops the worker if available memory stays below 2 GiB.".into(),
            PAGED => "Covers the draft, the verifier and a variable expert cache. Missing weights are read from your original files.".into(),
            DFLASH => "The draft and verifier share the GPU budget. Experts are split between RAM and GPU memory across all 40 layers.".into(),
            slots => format!(
                "Experts from {} layers are mapped into RAM and share {slots} GPU slots per layer. The lookup table stays on disk.",
                Ring::new(c.ctx, slots).layers
            ),
        }
    }
}
fn issue_free(m: &Model, dev: &Device, c: Choice, slots: u64) -> bool {
    Engine::check(m, dev, c.ctx, c.gpu, slots).is_ok()
}

#[cfg(test)]
mod tests {
    use super::percent;
    #[test]
    fn reads_progress_from_job_labels() {
        assert_eq!(percent("Downloading  42%"), Some(42));
        assert_eq!(percent("Verified 7% · Waiting for memory"), Some(7));
        assert_eq!(percent("Loading Mosaic expert cache  ·  12s"), None);
    }
}
