//! Studio's controller. It owns every model, chat and worker. The interface
//! only renders snapshots and sends commands, so it can reload at any time.
use crate::{
    book::{Book, Thread, Turn},
    engine::{Config, Engine, Stats, Trial},
    hub::{self, Download},
    model::{self, Device, Model},
    native::{self, WindowsBackend},
    tools::{self, Policy, Rules, Step},
    update::{self, Updates},
};
use anyhow::{Context as _, Result, bail, ensure};
use async_channel::{Receiver, Sender};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};
use tokio::{runtime::Handle, task::AbortHandle};
pub mod api;
pub mod commands;
mod planner;
mod updates;
mod view;
pub mod window;
use planner::{Goal, Plan};

type Emit = Box<dyn Fn(&str, Value) + Send + Sync>;
pub struct Core {
    state: Mutex<Studio>,
    emit: Emit,
    rt: Handle,
}
pub type App = Arc<Core>;

enum Event {
    Progress(String),
    Imported(Model),
    Unloaded,
    Awake(Engine),
    Hub(Vec<Download>),
    Ready(Engine, Option<Trial>, Option<String>),
    Servers(Vec<Engine>),
    Delta(String),
    Answer(String, Stats),
    Ask(Step),
    Ran(Step),
    Failed(String),
}
struct Job {
    id: u64,
    label: String,
    kind: &'static str,
    thread: Option<u64>,
    // UTF-16 length already streamed. The interface uses it to place deltas.
    sent: usize,
    abort: AbortHandle,
    events: Receiver<Event>,
}
/// What the setup screen controls for one model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub ctx: u32,
    pub gpu: bool,
    pub goal: Goal,
    pub automatic: bool,
}
#[derive(Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sent {
    Queued,
    Waking,
    NoModel,
    ConfirmServer,
}
pub struct Studio {
    updates: Updates,
    home: PathBuf,
    book: Book,
    device: Device,
    engine: Option<Engine>,
    last_active: Instant,
    starter: Option<PathBuf>,
    local_qwen4: Option<PathBuf>,
    remote: Vec<Download>,
    servers: Vec<Engine>,
    job: Option<Job>,
    serial: u64,
    queue: VecDeque<(u64, String)>,
    warm_disk: bool,
    // Why the last setup job failed, for API clients that started it.
    failure: String,
    api: api::Server,
}

impl Core {
    pub fn new(
        rt: Handle,
        home: PathBuf,
        book: Book,
        emit: impl Fn(&str, Value) + Send + Sync + 'static,
    ) -> App {
        let studio = crate::studio_dir();
        let root = studio.parent().unwrap_or(&studio);
        let sample = root.join("models/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        let first = root.join("research/qwen4-35b-a3b/frontier/refresh/exact93/Qwen4-35B-A3B-MSC-Unified-00001-of-00002.gguf");
        Arc::new(Self {
            state: Mutex::new(Studio {
                updates: Updates::default(),
                home,
                book,
                device: Device::default(),
                engine: None,
                last_active: Instant::now(),
                starter: sample.is_file().then_some(sample),
                local_qwen4: model::parts(&first)
                    .is_ok_and(|parts| parts.iter().all(|p| p.is_file()))
                    .then_some(first),
                remote: vec![],
                servers: vec![],
                job: None,
                serial: 0,
                queue: VecDeque::new(),
                warm_disk: false,
                failure: String::new(),
                api: api::Server::default(),
            }),
            emit: Box::new(emit),
            rt,
        })
    }
    fn lock(&self) -> MutexGuard<'_, Studio> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    // Every change goes through here so that the interface always gets the
    // state produced by the change, in order.
    fn update<T>(self: &Arc<Self>, f: impl FnOnce(&mut Studio, &App) -> T) -> T {
        let mut s = self.lock();
        let result = f(&mut s, self);
        (self.emit)("state", s.snapshot());
        result
    }
    fn toast(&self, kind: &str, text: impl Into<String>) {
        (self.emit)("toast", json!({"kind": kind, "text": text.into()}));
    }
    fn go(&self, page: &str, id: Value) {
        (self.emit)("go", json!({"page": page, "id": id}));
    }

    /// Start background monitoring once the interface can receive events.
    pub fn watch(self: &Arc<Self>) {
        self.update(|s, core| {
            s.refresh(core);
            s.restart_api(core);
        });
        let core = self.clone();
        self.rt.spawn(async move {
            let mut previous = None;
            let mut refreshed = Instant::now();
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let watch = {
                    let s = core.lock();
                    !s.busy() && s.api.active() == 0 && s.unified_running()
                };
                let (warm, sample) = tokio::task::spawn_blocking(move || {
                    (
                        cfg!(target_os = "linux") && model::storage_at_limit(64000, 82000),
                        watch.then(crate::mosaic::Pressure::read),
                    )
                })
                .await
                .unwrap_or_default();
                let refresh = refreshed.elapsed() >= Duration::from_secs(15);
                if refresh {
                    refreshed = Instant::now();
                }
                core.tick(warm, sample, previous, refresh);
                previous = sample;
            }
        });
        self.schedule_updates();
    }
    fn tick(
        self: &Arc<Self>,
        warm: bool,
        sample: Option<crate::mosaic::Pressure>,
        previous: Option<crate::mosaic::Pressure>,
        refresh: bool,
    ) {
        let mut s = self.lock();
        let mut changed = s.warm_disk != warm;
        s.warm_disk = warm;
        if let Some(message) = s
            .engine
            .as_ref()
            .and_then(Engine::exit_message)
            .map(str::to_owned)
        {
            s.worker_gone();
            self.toast("error", message);
            changed = true;
        }
        if let Some(now) = sample
            && now.should_sleep(previous, s.last_active.elapsed())
            && !s.busy()
            && s.api.active() == 0
            && s.unified_running()
            && let Some(e) = s.engine.as_mut()
        {
            e.suspend();
            changed = true;
        }
        // A partly loaded model is already consuming the memory shown in
        // the setup estimate.
        if refresh && (s.job.is_none() || s.engine.as_ref().is_some_and(|e| !e.stopped())) {
            s.refresh(self);
        }
        if changed {
            (self.emit)("state", s.snapshot());
        }
    }
    pub fn shutdown(&self) {
        let mut s = self.lock();
        s.cancel();
        s.engine = None;
        s.api = api::Server::default();
        s.park_queue();
        let _ = s.book.save(&s.home);
    }
    pub fn save_draft(&self, id: u64, text: String) {
        let mut s = self.lock();
        if let Ok(t) = s.book.thread(id) {
            t.draft = text;
            // Typing counts as use. Don't put the model to sleep mid-sentence.
            s.last_active = Instant::now();
        }
    }
}

impl Studio {
    fn unified_running(&self) -> bool {
        self.engine
            .as_ref()
            .is_some_and(|e| !e.stopped() && e.config.as_ref().is_some_and(|c| c.model.unified))
    }
    fn worker_gone(&mut self) {
        self.cancel();
        self.engine = None;
        for t in &mut self.book.threads {
            if t.waiting() {
                t.current().status = "Interrupted".into();
                t.rev += 1;
            }
        }
        self.park_queue();
        let _ = self.book.save(&self.home);
    }
    // Keep queued text in its chat instead of losing it with the worker.
    fn park_queue(&mut self) {
        while let Some((id, question)) = self.queue.pop_front() {
            if let Ok(t) = self.book.thread(id) {
                t.turns.push(Turn {
                    question,
                    status: "Unsent".into(),
                    ..Default::default()
                });
                t.rev += 1;
            }
        }
    }
    // Do not count the worker we are about to replace against its own budget.
    // Engine::start takes a fresh device reading after the previous lease ends.
    fn setup_device(&self) -> Device {
        self.engine
            .as_ref()
            .and_then(|e| e.before_load.as_ref())
            .unwrap_or(&self.device)
            .clone()
            .with_limit(self.book.ram_limit_gib)
            .with_more_vram(self.book.more_vram)
    }
    fn preferred_gpu(&self, m: &Model, ctx: u32, goal: Goal) -> bool {
        m.unified
            || (!self.device.gpu.is_empty()
                && match goal {
                    Goal::Balanced => m.estimate(ctx) <= self.setup_device().budget(true),
                    Goal::Speed | Goal::DFlash => true,
                    Goal::Desktop => false,
                })
    }
    fn model(&self, id: &str) -> Result<&Model> {
        self.book
            .models
            .iter()
            .find(|m| m.path.to_string_lossy() == id)
            .context("This model is no longer in your library.")
    }
    fn plan(&self, m: &Model, c: Choice) -> Plan {
        Plan::new(m, &self.setup_device(), c.ctx, c.gpu, c.goal)
    }
    fn default_choice(&self, m: &Model) -> Choice {
        let last = self
            .book
            .trials
            .iter()
            .rev()
            .find(|t| t.config.model == *m && t.config.backend == self.device.backend);
        let ctx = last.map_or((if m.unified { 8192 } else { 4096 }).min(m.limit), |t| {
            t.config.ctx
        });
        // Start with the smaller local verifier when Balanced has no room.
        let dev = self.setup_device();
        let full = m.unified && Plan::new(m, &dev, ctx, true, Goal::Balanced).over();
        let goal = if full && crate::engine::cached_draft(m, &dev, ctx).is_some() {
            Goal::DFlash
        } else {
            Goal::Balanced
        };
        Choice {
            ctx,
            goal,
            automatic: last.is_none(),
            gpu: last.map_or_else(
                || self.preferred_gpu(m, ctx, Goal::Balanced),
                |t| t.config.gpu,
            ),
        }
    }
    // Keep a requested combination valid as the context or device changes.
    fn settle(&self, m: &Model, mut c: Choice) -> Choice {
        c.ctx = c.ctx.min(m.limit);
        if (c.goal == Goal::DFlash && !(m.unified && crate::engine::has_draft_worker(c.ctx)))
            || (m.unified && c.ctx == crate::mosaic::LONG && c.goal == Goal::Speed)
            || (m.unified && native::ENABLED && !matches!(c.goal, Goal::Balanced | Goal::DFlash))
        {
            c.goal = Goal::Balanced;
        }
        if c.automatic || m.unified {
            c.gpu = self.preferred_gpu(m, c.ctx, c.goal);
        }
        c
    }
    fn preferred_backend(&self) -> WindowsBackend {
        native::override_backend()
            .ok()
            .flatten()
            .unwrap_or(self.book.windows_backend)
    }
    fn refresh(&self, core: &App) {
        let pref = self.preferred_backend();
        let core = core.clone();
        core.rt.clone().spawn(async move {
            let Ok(d) = tokio::task::spawn_blocking(move || Device::detect_for(pref)).await else {
                return;
            };
            core.update(|s, _| {
                if s.preferred_backend() == pref {
                    s.device = d;
                }
            });
        });
    }
    fn save(&self, core: &App) {
        if let Err(e) = self.book.save(&self.home) {
            core.toast("error", format!("Could not save your library. {e}"));
        }
    }
    fn busy(&self) -> bool {
        self.job.is_some()
            || self.book.threads.iter().any(Thread::waiting)
            || !self.queue.is_empty()
    }
    fn free(&self, action: &str) -> Result<()> {
        ensure!(
            !self.busy(),
            "Finish or stop the current work before {action}."
        );
        Ok(())
    }
    fn new_thread(&mut self) -> u64 {
        let spare = self
            .book
            .threads
            .iter()
            .rev()
            .find(|t| t.turns.is_empty() && t.draft.is_empty() && t.project.is_none());
        match spare {
            Some(t) => t.id,
            None => self.book.add_thread(),
        }
    }

    // Jobs never hold the lock. A cancelled job cannot publish later events.
    fn task<F: Future<Output = Result<Event>> + Send + 'static>(
        &mut self,
        core: &App,
        label: &str,
        kind: &'static str,
        thread: Option<u64>,
        run: impl FnOnce(Sender<Event>) -> F,
    ) -> Result<()> {
        ensure!(
            self.job.is_none() && !self.book.threads.iter().any(Thread::waiting),
            "Finish the current job or review the tool request first."
        );
        self.serial += 1;
        let id = self.serial;
        let (tx, rx) = async_channel::unbounded();
        let fut = run(tx.clone());
        let abort = core
            .rt
            .spawn(async move {
                let result = fut
                    .await
                    .unwrap_or_else(|e| Event::Failed(format!("{e:#}")));
                let _ = tx.send(result).await;
            })
            .abort_handle();
        self.job = Some(Job {
            id,
            label: label.to_owned(),
            kind,
            thread,
            sent: 0,
            abort,
            events: rx.clone(),
        });
        let core = core.clone();
        core.rt.clone().spawn(async move {
            while let Ok(ev) = rx.recv().await {
                let mut s = core.lock();
                s.last_active = Instant::now();
                let Some(job) = s.job.as_mut().filter(|j| j.id == id) else {
                    break;
                };
                match ev {
                    Event::Delta(text) => s.delta(&core, text),
                    Event::Progress(label) => {
                        job.label = label;
                        (core.emit)("state", s.snapshot());
                    }
                    last => {
                        s.job = None;
                        s.finish(&core, last, thread);
                        (core.emit)("state", s.snapshot());
                        break;
                    }
                }
            }
        });
        Ok(())
    }
    fn delta(&mut self, core: &App, text: String) {
        let Some(job) = self.job.as_mut() else { return };
        let Some(id) = job.thread else { return };
        let at = job.sent;
        job.sent += text.encode_utf16().count();
        if let Ok(t) = self.book.thread(id) {
            t.current().reply.push_str(&text);
            (core.emit)("delta", json!({"id": id, "at": at, "text": text}));
        }
    }
    fn finish(&mut self, core: &App, ev: Event, thread: Option<u64>) {
        match ev {
            Event::Progress(_) | Event::Delta(_) => unreachable!("handled while running"),
            Event::Unloaded => self.refresh(core),
            Event::Awake(e) => {
                self.engine = Some(e);
                self.refresh(core);
                // The interface resends only if the draft is still unchanged.
                (core.emit)("awake", Value::Null);
            }
            Event::Imported(m) => {
                let id = m.path.to_string_lossy().into_owned();
                self.book.insert(m);
                self.remote.clear();
                core.go("model", json!(id));
            }
            Event::Hub(list) => self.remote = list,
            Event::Servers(servers) => self.servers = servers,
            Event::Ready(e, trial, note) => {
                if let Some(t) = trial {
                    self.book.trials.retain(|old| old.config != t.config);
                    self.book.trials.push(t);
                }
                if let Some(note) = note {
                    core.toast("info", note);
                }
                self.attach(core, e);
            }
            Event::Failed(msg) => {
                let turn = thread.and_then(|id| self.book.thread(id).ok());
                if let Some(t) = turn {
                    t.rev += 1;
                    let turn = t.current();
                    turn.status = "Stopped".into();
                    if let Some(step) = turn.steps.last_mut().filter(|s| s.output.is_empty()) {
                        step.output = msg.clone()
                    }
                } else {
                    self.failure = msg.clone();
                    self.refresh(core);
                }
                core.toast("error", msg);
            }
            Event::Answer(reply, stats) => {
                if let Some(t) = thread.and_then(|id| self.book.thread(id).ok()) {
                    t.rev += 1;
                    t.updated = update::now();
                    t.usage = stats.total;
                    let turn = t.current();
                    turn.status = if stats.limited {
                        "Length limit"
                    } else {
                        "Done"
                    }
                    .into();
                    turn.stats = Some(stats);
                    turn.reply = reply;
                }
            }
            Event::Ask(step) => {
                if let Some(t) = thread.and_then(|id| self.book.thread(id).ok()) {
                    t.rev += 1;
                    t.usage = step.usage;
                    t.current().steps.push(step);
                    t.current().status = "Needs you".into();
                }
                self.save(core);
                return;
            }
            Event::Ran(step) => {
                if let Some(id) = thread {
                    self.ran(core, id, step)
                }
                return;
            }
        }
        self.save(core);
        if thread.is_some() {
            self.next(core)
        }
    }
    fn ran(&mut self, core: &App, id: u64, mut step: Step) {
        let Ok(t) = self.book.thread(id) else { return };
        if step.call.tool == "write" && !step.applied && step.output.is_empty() {
            step.output = match t.project.as_deref() {
                Some(path) if t.agent && t.rules.write == Policy::Allow => {
                    tools::apply(path, &mut step).unwrap_or_else(|e| format!("Failed. {e}"))
                }
                _ => "Failed. File permission changed. No file saved.".into(),
            };
        }
        t.rev += 1;
        t.usage = step.usage;
        let turn = t.current();
        if turn.steps.last().is_some_and(|s| s.output.is_empty()) {
            turn.steps.pop();
        }
        turn.steps.push(step);
        let direct = turn.steps.last().and_then(Step::direct_result);
        let done = direct.is_some();
        if let Some(reply) = direct {
            turn.reply = reply;
            turn.status = "Done".into();
        }
        self.save(core);
        if done {
            self.next(core)
        } else {
            self.infer(core, id)
        }
    }
    fn cancel(&mut self) {
        if let Some(j) = self.job.take() {
            // Blocking verification loops poll the channel between chunks.
            j.events.close();
            j.abort.abort();
            if let Some(t) = j.thread.and_then(|id| self.book.thread(id).ok()) {
                t.rev += 1;
                let turn = t.current();
                turn.status = "Stopped".into();
                if let Some(s) = turn.steps.last_mut().filter(|s| s.output.is_empty()) {
                    s.output = "Stopped".into()
                }
            }
        }
    }
    fn stop(&mut self, core: &App) {
        self.cancel();
        if !self.queue.is_empty() {
            core.toast("info", "Stopped. Queued messages are paused.");
        }
        self.save(core)
    }
    fn import(&mut self, core: &App, path: PathBuf) -> Result<()> {
        self.task(
            core,
            "Reading model file",
            "import",
            None,
            move |tx| async move {
                let path = std::path::absolute(path)?;
                tokio::task::spawn_blocking(move || import_verified(&tx, &path)).await?
            },
        )
    }
    fn resolve(&mut self, core: &App, source: String) -> Result<()> {
        let source = source.trim().to_owned();
        if Path::new(&source).is_absolute() {
            return self.import(core, source.into());
        }
        self.remote.clear();
        self.task(
            core,
            "Checking Hugging Face",
            "resolve",
            None,
            move |_| async move { Ok(Event::Hub(hub::resolve(&source).await?)) },
        )
    }
    fn download(&mut self, core: &App, i: usize) -> Result<()> {
        let plan = self
            .remote
            .get(i)
            .context("Look up this model again.")?
            .clone();
        let home = self.home.clone();
        if let Some(old) = self.book.models.iter().find(|m| plan.matches(m)) {
            let path = old.path.clone();
            return self.import(core, path);
        }
        self.task(
            core,
            "Starting download",
            "download",
            None,
            move |tx| async move {
                let mut p = 0;
                let file = plan
                    .fetch(&home, |n, t| progress(&tx, "Downloading", &mut p, n, t))
                    .await?;
                tokio::task::spawn_blocking(move || import_verified(&tx, &file)).await?
            },
        )
    }
    fn connect(&mut self, core: &App, port: u16) -> Result<()> {
        self.servers.clear();
        self.task(
            core,
            "Looking for local models",
            "connect",
            None,
            move |_| async move { Ok(Event::Servers(Engine::connect(port).await?)) },
        )
    }
    fn attach(&mut self, core: &App, e: Engine) {
        if let Some(cfg) = &e.config {
            self.book.recent = cfg.model.path.clone();
        }
        self.last_active = Instant::now();
        self.engine = Some(e);
        self.refresh(core);
        core.go("ready", Value::Null);
    }
    fn use_server(&mut self, core: &App, i: usize) -> Result<()> {
        self.free("changing the model")?;
        let server = self.servers.get(i).context("Find this server again.")?;
        let server = server.clone();
        self.attach(core, server);
        Ok(())
    }
    fn unload(&mut self, core: &App) -> Result<()> {
        self.free("unloading the model")?;
        self.api_idle()?;
        let Some(e) = self.engine.take() else {
            return Ok(());
        };
        self.task(
            core,
            "Unloading model",
            "unload",
            None,
            move |_| async move {
                e.release().await?;
                Ok(Event::Unloaded)
            },
        )
    }
    fn config(&self, m: &Model, c: Choice) -> Config {
        let slots = self.plan(m, c).slots;
        Config {
            ram_limit_gib: self.book.ram_limit_gib,
            more_vram: slots == crate::mosaic::PAGED && self.book.more_vram,
            backend: self.device.backend,
            model: m.clone(),
            ctx: crate::mosaic::window(c.ctx, slots),
            gpu: c.gpu,
            slots,
        }
    }
    /// `check` repeats the three-answer comparison. `original` skips it and
    /// leaves prompt caching off.
    fn load(
        &mut self,
        core: &App,
        id: &str,
        choice: Option<Choice>,
        check: bool,
        original: bool,
        remote: bool,
    ) -> Result<()> {
        // `remote` marks a load started by the local server itself.
        if !remote {
            self.api_idle()?;
        }
        ensure!(
            !(cfg!(windows) && self.device.backend == WindowsBackend::Auto),
            "Still checking which GPU backends work here. Try again in a moment."
        );
        self.free("changing the model")?;
        let m = self.model(id)?.clone();
        let c = self.settle(&m, choice.unwrap_or_else(|| self.default_choice(&m)));
        let cfg = self.config(&m, c);
        let current = self
            .engine
            .as_ref()
            .filter(|e| !e.stopped() && e.config.as_ref() == Some(&cfg))
            .cloned();
        if let Some(e) = current.clone()
            && (m.unified || !(check || original))
        {
            self.attach(core, e);
            return Ok(());
        }
        if !m.unified || cfg.ram_limit_gib != 0 {
            Engine::check(&m, &self.setup_device(), c.ctx, c.gpu, cfg.slots)?;
        }
        if original {
            for t in &mut self.book.trials {
                if t.config == cfg {
                    t.cache = false;
                }
            }
        }
        let saved = self
            .book
            .trials
            .iter()
            .find(|t| t.config == cfg)
            .map(|t| (t.device.clone(), t.build.clone()));
        let home = self.home.clone();
        let active = self.engine.take();
        self.task(core, "Starting", "load", None, move |tx| async move {
            let update = |s: &str| {
                let _ = tx.try_send(Event::Progress(s.into()));
            };
            let engine = if let Some(e) = current {
                e
            } else {
                if let Some(e) = active {
                    update("Unloading previous model");
                    e.release().await?;
                }
                Engine::start(cfg, &home, |s| {
                    ensure!(!tx.is_closed(), "Cancelled");
                    update(s);
                    Ok(())
                })
                .await?
            };
            // Re-run the check when the driver, GPU or worker changed.
            let known = saved
                .is_some_and(|(device, build)| device == engine.device && build == engine.build);
            if engine.config.as_ref().is_some_and(|c| c.model.unified)
                || original
                || (known && !check)
            {
                return Ok(Event::Ready(engine, None, None));
            }
            match engine.compare(update).await {
                Ok(trial) => {
                    let note = trial
                        .cache
                        .then(|| "All three check answers matched. Prompt caching is on.".into());
                    Ok(Event::Ready(engine, Some(trial), note))
                }
                // A model that misses the arithmetic check can still chat.
                // Only a worker that stopped is a failed load.
                Err(err) => {
                    if let Some(message) = engine.exit_message() {
                        bail!("{message}")
                    }
                    Ok(Event::Ready(
                        engine,
                        None,
                        Some(format!("Loaded without prompt caching. {err}")),
                    ))
                }
            }
        })
    }

    fn wake(&mut self, core: &App, engine: Engine) -> Result<()> {
        let home = self.home.clone();
        self.task(core, "Waking Mosaic", "load", None, move |tx| async move {
            let cfg = engine.config.clone().context("Missing model settings")?;
            engine.release().await?;
            let e = Engine::start(cfg, &home, |label| {
                ensure!(!tx.is_closed(), "Cancelled");
                let _ = tx.try_send(Event::Progress(label.into()));
                Ok(())
            })
            .await?;
            Ok(Event::Awake(e))
        })
    }
    fn recent_model(&self) -> Option<Model> {
        let used = self.book.models.iter().find(|m| m.path == self.book.recent);
        used.or(self.book.models.first()).cloned()
    }

    fn send(&mut self, core: &App, id: u64, text: &str, confirmed: bool) -> Result<Sent> {
        let text = text.trim().to_owned();
        ensure!(!text.is_empty(), "Write a message first.");
        let Some(engine) = self.engine.clone() else {
            return Ok(Sent::NoModel);
        };
        let t = self.book.thread(id)?;
        if engine.config.is_none() && !t.turns.is_empty() && t.identity != engine.identity() {
            if !confirmed {
                return Ok(Sent::ConfirmServer);
            }
            t.identity = engine.identity();
        }
        let kib = if engine.dflash() && engine.ctx == crate::mosaic::LONG && !t.agent {
            512
        } else {
            32
        };
        ensure!(
            text.len() <= kib * 1024,
            "Use a message of at most {kib} KiB."
        );
        ensure!(
            self.job.as_ref().is_none_or(|j| j.thread.is_some()),
            "Wait for setup to finish."
        );
        if engine.sleeping() {
            self.wake(core, engine)?;
            return Ok(Sent::Waking);
        }
        let t = self.book.thread(id)?;
        t.draft.clear();
        t.updated = update::now();
        if t.waiting() {
            t.rev += 1;
            let turn = t.current();
            turn.status = "Redirected".into();
            if let Some(step) = turn.steps.last_mut() {
                step.output = "Declined by user".into();
            }
            self.queue.push_front((id, text))
        } else {
            self.queue.push_back((id, text))
        }
        self.next(core);
        Ok(Sent::Queued)
    }
    /// Run the last message again. Turns that changed files keep their undo
    /// record, so they must be undone first.
    fn retry(&mut self, core: &App, id: u64) -> Result<()> {
        let engine = self.engine.as_ref().context("Load a model first.")?;
        ensure!(
            !engine.sleeping(),
            "The model is asleep. Send a message to wake it."
        );
        ensure!(self.job.is_none(), "Wait for the current reply.");
        let (identity, managed) = (engine.identity(), engine.config.is_some());
        let t = self.book.thread(id)?;
        ensure!(!t.waiting(), "Review the pending action first.");
        ensure!(
            managed || t.identity == identity,
            "Send a new message to confirm sharing this chat with the local server."
        );
        let last = t.turns.last().context("Nothing to retry yet.")?;
        ensure!(
            last.steps.iter().all(|s| !s.applied),
            "Undo this turn's file changes before retrying."
        );
        let question = last.question.clone();
        t.turns.pop();
        t.rev += 1;
        self.queue.push_front((id, question));
        self.next(core);
        Ok(())
    }
    fn next(&mut self, core: &App) {
        if self.job.is_some() || self.book.threads.iter().any(Thread::waiting) {
            return;
        }
        let Some((identity, name)) = self.engine.as_ref().map(|e| (e.identity(), e.name.clone()))
        else {
            return;
        };
        let Some((id, text)) = self.queue.pop_front() else {
            return;
        };
        let Ok(t) = self.book.thread(id) else {
            return self.next(core);
        };
        t.identity = identity;
        t.rev += 1;
        if text.eq_ignore_ascii_case("continue")
            && t.turns.last().is_some_and(|u| {
                matches!(u.status.as_str(), "Stopped" | "Interrupted") && u.reply.is_empty()
            })
        {
            t.current().status = "Working".into()
        } else {
            t.turns.push(Turn {
                question: text,
                status: "Working".into(),
                model: name,
                ..Default::default()
            })
        }
        self.save(core);
        self.infer(core, id)
    }
    fn infer(&mut self, core: &App, id: u64) {
        let Some(e) = self.engine.clone() else { return };
        let cache = self.book.cache(&e);
        let Ok(t) = self.book.thread(id) else { return };
        if t.last().steps.len() >= 8 {
            t.current().status = "Step limit".into();
            t.rev += 1;
            core.toast(
                "info",
                "Eight tool steps reached. Review the results before continuing.",
            );
            return self.save(core);
        }
        let prompt = t.prompt();
        let rules = t.rules.clone();
        let root = t.project.clone();
        let last = t.last().steps.last().cloned();
        let previous = t
            .last()
            .steps
            .iter()
            .map(|s| s.call.clone())
            .collect::<Vec<_>>();
        let result = self.task(core, "Generating", "reply", Some(id), move |tx| async move {
            let (mut messages, schema) = prompt?;
            for attempt in 0..3 {
                let (output, stats) = e
                    .stream(messages.clone(), cache, schema.clone(), |s| {
                        if schema.is_none() {
                            let _ = tx.try_send(Event::Delta(s));
                        }
                    })
                    .await?;
                if schema.is_some() && stats.limited {
                    ensure!(attempt == 0, "The proposed change was too long. No partial action ran. Ask for one smaller file at a time.");
                    messages.push(json!({"role":"user","content":"The previous object exceeded the reply limit. Return one short complete action. For code, write one minimal file under 1500 tokens."}));
                    continue;
                }
                if schema.is_none() {
                    return Ok(Event::Answer(output, stats));
                }
                let call = match tools::parse(&output, &rules, root.is_some()) {
                    Ok(c) => c,
                    Err(err) if attempt < 2 => {
                        let correction = format!("Invalid call. {err}. Return a valid object.");
                        messages.push(json!({"role":"user","content":correction}));
                        continue;
                    }
                    Err(err) => return Err(err),
                };
                if call.tool == "answer" {
                    return Ok(Event::Answer(call.text, stats));
                }
                if let Some(step) = &last
                    && step.call.tool == call.tool
                    && step.call.input == call.input
                    && !step.output.starts_with("Failed.")
                    && (step.applied || call.tool == "tests")
                {
                    let reply = format!(
                        "{}\nThe model requested the same action again. I stopped before repeating it.",
                        step.output
                    );
                    return Ok(Event::Answer(reply, stats));
                }
                ensure!(
                    previous.iter().filter(|old| **old == call).count() < 2,
                    "Repeated call stopped. Please clarify the next step."
                );
                let ask = rules.policy(&call.tool, root.is_some()) == Policy::Ask;
                let mut step = Step::pending(call);
                step.usage = stats.total;
                if ask || step.call.tool == "write" {
                    if let Some(path) = &root {
                        tools::preview(path, &mut step)?;
                    }
                    if ask {
                        return Ok(Event::Ask(step));
                    }
                    // Commit in the event that stores the undo record.
                    return Ok(Event::Ran(step));
                }
                step.output = tools::run(root.as_deref(), &mut step)
                    .await
                    .unwrap_or_else(|e| format!("Failed. {e}"));
                return Ok(Event::Ran(step));
            }
            unreachable!()
        });
        if let Err(e) = result {
            core.toast("error", e.to_string());
        }
    }
    fn decide(&mut self, core: &App, id: u64, allow: bool) -> Result<()> {
        ensure!(self.job.is_none(), "Wait for the current job.");
        let t = self.book.thread(id)?;
        ensure!(t.waiting(), "This request was already handled.");
        t.rev += 1;
        let root = t.project.clone();
        let mut step = t
            .last()
            .steps
            .last()
            .context("Missing tool request")?
            .clone();
        if !allow || t.rules.policy(&step.call.tool, root.is_some()) == Policy::Off {
            let turn = t.current();
            turn.status = "Declined".into();
            if let Some(s) = turn.steps.last_mut() {
                s.output = "Declined by user".into();
            }
            self.save(core);
            self.next(core);
            return Ok(());
        }
        t.current().status = "Working".into();
        if step.call.tool == "write" {
            // Keep approval, atomic replacement and its undo record together.
            let root = root.context("Choose a project folder")?;
            step.output = tools::apply(&root, &mut step).unwrap_or_else(|e| format!("Failed. {e}"));
            self.ran(core, id, step);
            return Ok(());
        }
        self.task(
            core,
            "Running tool",
            "tool",
            Some(id),
            move |_| async move {
                step.output = tools::run(root.as_deref(), &mut step)
                    .await
                    .unwrap_or_else(|e| format!("Failed. {e}"));
                Ok(Event::Ran(step))
            },
        )
    }
    fn undo(&mut self, core: &App, id: u64, from: usize) -> Result<()> {
        self.free("undoing changes")?;
        let t = self.book.thread(id)?;
        ensure!(from < t.turns.len(), "This turn no longer exists.");
        let root = t.project.clone().context("Choose a project folder")?;
        let mut steps = t.turns[from..]
            .iter_mut()
            .flat_map(|t| t.steps.iter_mut())
            .collect::<Vec<_>>();
        tools::undo(&root, &mut steps)?;
        for turn in &mut t.turns[from..] {
            turn.status = "Undone".into();
        }
        t.rev += 1;
        core.toast("info", "File edits undone. Later results are out of date.");
        self.save(core);
        Ok(())
    }
    fn set_mode(&mut self, core: &App, id: u64, mode: &str) -> Result<()> {
        self.free("changing permissions")?;
        let t = self.book.thread(id)?;
        (t.agent, t.rules) = match mode {
            "chat" => (false, Rules::default()),
            "ask" => (true, Rules::default()),
            "read" => (true, Rules::read_only()),
            "full" => (true, Rules::full()),
            _ => bail!("Unknown permission mode"),
        };
        t.rev += 1;
        self.save(core);
        Ok(())
    }
    fn set_rule(&mut self, core: &App, id: u64, tool: &str, policy: Policy) -> Result<()> {
        self.free("changing permissions")?;
        let t = self.book.thread(id)?;
        t.agent = true;
        *match tool {
            "calc" => &mut t.rules.calc,
            "read" => &mut t.rules.read,
            "write" => &mut t.rules.write,
            "tests" => &mut t.rules.tests,
            _ => bail!("Unknown tool"),
        } = policy;
        t.rev += 1;
        self.save(core);
        Ok(())
    }
    fn set_project(&mut self, core: &App, id: u64, path: PathBuf) -> Result<()> {
        self.free("choosing a project")?;
        ensure!(path.is_dir(), "Choose a folder.");
        let t = self.book.thread(id)?;
        ensure!(
            t.project.is_none(),
            "Start a new chat to use a different project folder."
        );
        t.project = Some(path);
        t.agent = true;
        t.rev += 1;
        self.save(core);
        Ok(())
    }
    fn delete_thread(&mut self, core: &App, id: u64) -> Result<()> {
        if self.job.as_ref().is_some_and(|j| j.thread == Some(id)) {
            self.cancel();
        }
        self.queue.retain(|(thread, _)| *thread != id);
        self.book.threads.retain(|t| t.id != id);
        self.save(core);
        self.next(core);
        Ok(())
    }
    fn remove_model(&mut self, core: &App, id: &str) -> Result<()> {
        let m = self.model(id)?.clone();
        ensure!(
            self.engine
                .as_ref()
                .filter(|e| !e.stopped())
                .and_then(|e| e.config.as_ref())
                .is_none_or(|c| c.model != m),
            "Unload this model first."
        );
        self.book.models.retain(|old| old.path != m.path);
        self.save(core);
        Ok(())
    }
    fn choose_backend(&mut self, core: &App, backend: WindowsBackend) -> Result<()> {
        if self.book.windows_backend == backend {
            return Ok(());
        }
        self.free("switching the GPU backend")?;
        let managed = self.engine.as_ref().filter(|e| e.config.is_some());
        ensure!(
            managed.is_none_or(Engine::stopped),
            "Unload the model before switching the GPU backend."
        );
        if managed.is_some() {
            self.engine = None;
        }
        self.book.windows_backend = backend;
        self.device = Device::default();
        self.save(core);
        self.refresh(core);
        Ok(())
    }
}

fn import_verified(tx: &Sender<Event>, path: &Path) -> Result<Event> {
    let m = model::inspect_with_status(path, |status| {
        ensure!(!tx.is_closed(), "Cancelled");
        let _ = tx.try_send(Event::Progress(status.into()));
        Ok(())
    })?;
    Ok(Event::Imported(m))
}
fn progress(tx: &Sender<Event>, label: &str, last: &mut u64, n: u64, total: u64) -> Result<()> {
    ensure!(!tx.is_closed(), "Cancelled");
    let p = n * 100 / total.max(1);
    if p != *last {
        *last = p;
        let _ = tx.try_send(Event::Progress(format!("{label}  {p}%")));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
