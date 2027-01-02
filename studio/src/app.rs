use crate::{
    book::{Book, Thread, Turn},
    engine::{Config, Engine, Stats, Trial},
    hub::{self, Download},
    model::{self, Device, Model},
    native::{self, WindowsBackend},
    tools::{self, Policy, Step},
    update::{self, Phase, Updates},
};
use anyhow::{Context as _, Result, ensure};
use async_channel::Sender;
use gpui::{Context, prelude::*, *};
use gpui_component::{
    Root, Theme, ThemeMode,
    input::{InputEvent, InputState},
};
use std::{
    collections::{HashSet, VecDeque},
    path::PathBuf,
    time::{Duration, Instant},
};
use tokio::{runtime::Handle, task::AbortHandle};
mod planner;
mod updates;
mod view;
use planner::{Bank, Goal, Plan};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Page {
    Add,
    Library,
    Setup(usize),
    Files(usize),
    Memory(usize),
    Chat(usize),
    Tools(usize),
    Compare,
    Settings,
    Device,
}
#[derive(Clone, Copy, PartialEq)]
enum Menu {
    Models,
    Mode,
    ConfirmServer,
    ConfirmUndo(usize),
    None,
}
#[derive(Clone, Copy, PartialEq)]
enum Load {
    Mosaic,
    Original,
    Compare,
    Reopen,
}
enum Event {
    Progress(String),
    Imported(Model),
    Unloaded,
    Awake(Engine, usize, String),
    Hub(Vec<Download>),
    Ready(Engine, Option<Trial>, Load),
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
    thread: Option<usize>,
    abort: AbortHandle,
}
struct Studio {
    updates: Updates,
    home: PathBuf,
    book: Book,
    rt: Handle,
    device: Device,
    engine: Option<Engine>,
    last_active: Instant,
    starter: Option<PathBuf>,
    local_qwen4: Option<PathBuf>,
    page: Page,
    history: Vec<Page>,
    forward: Vec<Page>,
    menu: Menu,
    advanced: bool,
    selected: Option<usize>,
    goal: Goal,
    automatic: bool,
    rail_override: Option<bool>,
    travel: (f32, f32),
    transition: u64,
    ctx: u32,
    gpu: bool,
    remote: Vec<Download>,
    servers: Vec<Engine>,
    notice: String,
    input: Entity<InputState>,
    url: Entity<InputState>,
    port: Entity<InputState>,
    scroll: ScrollHandle,
    expanded: HashSet<(usize, usize)>,
    details: HashSet<(usize, usize, usize)>,
    job: Option<Job>,
    serial: u64,
    queue: VecDeque<(usize, String)>,
    last_chat: Option<usize>,
    warm_disk: bool,
    resume: Option<usize>,
    show_turns: usize,
}
pub fn launch(rt: Handle, home: PathBuf, book: Book, start: Option<PathBuf>) {
    Application::new()
        .with_assets(crate::assets::Assets::new())
        .run(move |cx| {
            gpui_component::init(cx);
            cx.bind_keys([KeyBinding::new(
                "shift-enter",
                gpui_component::input::Enter { secondary: true },
                Some("Input"),
            )]);
            cx.on_window_closed(|cx| {
                if cx.windows().is_empty() {
                    cx.quit()
                }
            })
            .detach();
            let bounds = Bounds::centered(None, size(px(1200.), px(800.)), cx);
            cx.open_window(
                WindowOptions {
                    app_id: Some("mosaic-studio".into()),
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(720.), px(540.))),
                    titlebar: Some(TitlebarOptions {
                        title: Some("Mosaic".into()),
                        traffic_light_position: Some(point(px(13.), px(20.))),
                        ..gpui_component::TitleBar::title_bar_options()
                    }),
                    window_decorations: Some(WindowDecorations::Client),
                    ..Default::default()
                },
                move |w, cx| {
                    Theme::change(
                        if book.light {
                            ThemeMode::Light
                        } else {
                            ThemeMode::Dark
                        },
                        Some(w),
                        cx,
                    );
                    let studio = cx.new(|cx| Studio::new(rt, home, book, start, w, cx));
                    cx.new(|cx| Root::new(studio, w, cx))
                },
            )
            .expect("Could not open a native GPUI window");
            cx.activate(true);
        });
}
impl Studio {
    fn new(
        rt: Handle,
        home: PathBuf,
        book: Book,
        start: Option<PathBuf>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let input = cx.new(|cx| {
            InputState::new(w, cx)
                .auto_grow(1, 7)
                .placeholder("Message Mosaic…")
        });
        let url = cx.new(|cx| {
            InputState::new(w, cx).placeholder("huggingface.co/owner/model or local path")
        });
        let port = cx.new(|cx| InputState::new(w, cx).default_value("8080"));
        cx.subscribe_in(&input, w, |_, _, ev, _, cx| {
            if matches!(ev, InputEvent::Change) {
                cx.notify()
            }
        })
        .detach();
        cx.subscribe_in(&url, w, |s, _, ev, w, cx| {
            if matches!(ev, InputEvent::PressEnter { .. }) {
                s.resolve(w, cx)
            }
        })
        .detach();
        cx.subscribe_in(&port, w, |s, _, ev, w, cx| {
            if matches!(ev, InputEvent::PressEnter { .. }) {
                s.connect(w, cx)
            }
        })
        .detach();
        cx.on_release(|s, cx| s.shutdown(cx)).detach();
        cx.on_app_quit(|s, cx| {
            s.shutdown(cx);
            async {}
        })
        .detach();
        let page = if book.models.is_empty() {
            Page::Add
        } else {
            Page::Library
        };
        let last_chat = book.threads.len().checked_sub(1);
        let studio = crate::studio_dir();
        let root = studio.parent().unwrap();
        let sample = root.join("models/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        let starter = sample.is_file().then_some(sample);
        let first = root.join("research/qwen4-35b-a3b/frontier/refresh/exact93/Qwen4-35B-A3B-MSC-Unified-00001-of-00002.gguf");
        let local_qwen4 = model::parts(&first)
            .is_ok_and(|parts| parts.iter().all(|p| p.is_file()))
            .then_some(first);
        let mut s = Self {
            updates: Updates::default(),
            home,
            book,
            rt,
            starter,
            local_qwen4,
            device: Device::default(),
            engine: None,
            last_active: Instant::now(),
            page,
            history: vec![],
            forward: vec![],
            menu: Menu::None,
            advanced: false,
            selected: None,
            goal: Goal::Balanced,
            automatic: true,
            rail_override: None,
            travel: (0., 0.),
            transition: 0,
            ctx: 4096,
            gpu: false,
            remote: vec![],
            servers: vec![],
            notice: String::new(),
            input,
            url,
            port,
            scroll: ScrollHandle::new(),
            expanded: HashSet::new(),
            details: HashSet::new(),
            job: None,
            serial: 0,
            queue: VecDeque::new(),
            last_chat,
            warm_disk: false,
            resume: None,
            show_turns: 32,
        };
        s.refresh(cx);
        s.schedule_updates(cx);
        cx.spawn(async move |weak, cx| {
            let mut previous = None;
            let mut refreshed = Instant::now();
            loop {
                gpui::Timer::after(Duration::from_secs(2)).await;
                let Ok(watch) = weak.update(cx, |s, _| {
                    !s.busy()
                        && s.engine.as_ref().is_some_and(|e| {
                            !e.stopped() && e.config.as_ref().is_some_and(|c| c.model.unified)
                        })
                }) else {
                    break;
                };
                let warm_disk = cfg!(target_os = "linux")
                    && cx
                        .background_executor()
                        .spawn(async { model::storage_at_limit(64000, 82000) })
                        .await;
                let sample = if watch {
                    Some(
                        cx.background_executor()
                            .spawn(async { crate::mosaic::Pressure::read() })
                            .await,
                    )
                } else {
                    None
                };
                if weak
                    .update(cx, |s, cx| {
                        if s.warm_disk != warm_disk {
                            s.warm_disk = warm_disk;
                            cx.notify();
                        }
                        if let Some(message) = s
                            .engine
                            .as_ref()
                            .and_then(Engine::exit_message)
                            .map(str::to_owned)
                        {
                            s.cancel();
                            s.engine = None;
                            for t in &mut s.book.threads {
                                if t.waiting() {
                                    t.current().status = "Interrupted".into();
                                }
                            }
                            while let Some((i, text)) = s.queue.pop_front() {
                                s.book.threads[i].turns.push(Turn {
                                    question: text,
                                    status: "Unsent".into(),
                                    ..Default::default()
                                });
                            }
                            s.notice = message;
                            s.save();
                        }
                        if let Some(now) = sample
                            && now.should_sleep(previous, s.last_active.elapsed())
                            && !s.busy()
                            && let Some(e) = s.engine.as_mut()
                            && !e.stopped()
                            && e.config.as_ref().is_some_and(|c| c.model.unified)
                        {
                            e.suspend();
                            cx.notify();
                        }
                        previous = sample;
                        // A partly loaded model is already consuming the
                        // memory shown in the setup estimate.
                        if refreshed.elapsed() >= Duration::from_secs(15)
                            && (s.job.is_none() || s.engine.as_ref().is_some_and(|e| !e.stopped()))
                        {
                            refreshed = Instant::now();
                            s.refresh(cx);
                        }
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
        if let Some(path) = start {
            s.import(path, w, cx)
        }
        s
    }
    fn shutdown(&mut self, cx: &App) {
        self.snapshot(cx);
        self.cancel();
        self.engine = None;
        while let Some((i, question)) = self.queue.pop_front() {
            self.book.threads[i].turns.push(Turn {
                question,
                status: "Unsent".into(),
                ..Default::default()
            });
        }
        self.save();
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
    }
    fn preferred_gpu(&self, m: &Model) -> bool {
        m.unified
            || (!self.device.gpu.is_empty()
                && match self.goal {
                    Goal::Balanced => m.estimate(self.ctx) <= self.setup_device().budget(true),
                    Goal::Speed | Goal::DFlash => true,
                    Goal::Desktop => false,
                })
    }
    fn update_placement(&mut self) {
        if self.automatic
            && let Some(i) = self.selected
        {
            self.gpu = self.preferred_gpu(&self.book.models[i]);
        }
    }
    fn preferred_backend(&self) -> WindowsBackend {
        native::override_backend()
            .ok()
            .flatten()
            .unwrap_or(self.book.windows_backend)
    }
    fn choose_backend(&mut self, backend: WindowsBackend, cx: &mut Context<Self>) {
        if self.book.windows_backend == backend {
            return;
        }
        if self.busy()
            || self
                .engine
                .as_ref()
                .is_some_and(|e| e.config.is_some() && !e.stopped())
        {
            self.notice =
                "Finish pending work and click Unload in the title bar before switching.".into();
            return;
        }
        if self.engine.as_ref().is_some_and(|e| e.config.is_some()) {
            self.engine = None;
        }
        self.notice.clear();
        self.book.windows_backend = backend;
        self.device = Device::default();
        self.save();
        self.refresh(cx);
    }
    fn refresh(&self, cx: &mut Context<Self>) {
        let pref = self.preferred_backend();
        let task = cx
            .background_executor()
            .spawn(async move { Device::detect_for(pref) });
        cx.spawn(async move |weak, cx| {
            let d = task.await;
            let _ = weak.update(cx, |s, cx| {
                if s.preferred_backend() != pref {
                    return;
                }
                s.device = d;
                s.update_placement();
                cx.notify()
            });
        })
        .detach()
    }
    fn save(&mut self) {
        if let Err(e) = self.book.save(&self.home) {
            self.notice = format!("Unable to save. {e}")
        }
    }
    fn snapshot(&mut self, cx: &App) {
        if let Page::Chat(i) = self.page {
            self.book.threads[i].draft = self.input.read(cx).value().to_string();
        }
    }
    fn go(&mut self, p: Page, w: &mut Window, cx: &mut Context<Self>) {
        if w.viewport_size().width < px(890.) {
            self.rail_override = None;
        }
        if self.page != p {
            self.history.push(self.page);
            self.forward.clear();
            self.switch(p, w, cx)
        }
        self.menu = Menu::None;
    }
    fn switch(&mut self, p: Page, w: &mut Window, cx: &mut Context<Self>) {
        self.snapshot(cx);
        if let Page::Chat(_) = self.page {
            self.save()
        }
        let level = |page| match page {
            Page::Memory(_) | Page::Files(_) => (3, 2),
            Page::Setup(_) => (2, 2),
            Page::Tools(_) => (2, 1),
            Page::Chat(_) => (1, 0),
            Page::Library => (1, 2),
            Page::Add => (1, 3),
            Page::Compare => (1, 4),
            Page::Device => (1, 5),
            Page::Settings => (1, 6),
        };
        let (old, from): (i32, i32) = level(self.page);
        let (new, to) = level(p);
        self.travel = if old == new {
            (0., (to - from).signum() as f32 * 14.)
        } else {
            ((new - old).signum() as f32 * 22., 0.)
        };
        self.page = p;
        self.menu = Menu::None;
        self.advanced = false;
        self.transition += 1;
        self.show_turns = 32;
        self.scroll = ScrollHandle::new();
        if let Page::Chat(i) = p {
            let t = &self.book.threads[i];
            self.last_chat = Some(i);
            self.input.update(cx, |a, cx| {
                a.set_placeholder("Message or describe a task…", w, cx);
                a.set_value(t.draft.clone(), w, cx);
                a.focus(w, cx);
            });
            self.scroll.scroll_to_bottom();
        }
        if let Page::Setup(i) | Page::Memory(i) | Page::Files(i) = p
            && self.selected != Some(i)
        {
            self.selected = Some(i);
            let m = &self.book.models[i];
            let last = self
                .book
                .trials
                .iter()
                .rev()
                .find(|t| t.config.model == *m && t.config.backend == self.device.backend);
            self.ctx = last.map_or((if m.unified { 8192 } else { 4096 }).min(m.limit), |t| {
                t.config.ctx
            });
            self.goal = Goal::Balanced;
            self.automatic = last.is_none();
            self.gpu = last.map_or(self.preferred_gpu(m), |t| t.config.gpu);
        }
        if matches!(p, Page::Setup(_) | Page::Device) {
            self.refresh(cx)
        }
        cx.notify()
    }
    fn history(&mut self, back: bool, w: &mut Window, cx: &mut Context<Self>) {
        let (from, to) = if back {
            (&mut self.history, &mut self.forward)
        } else {
            (&mut self.forward, &mut self.history)
        };
        if let Some(p) = from.pop() {
            to.push(self.page);
            self.switch(p, w, cx)
        }
    }
    fn thread(&mut self, new: bool, w: &mut Window, cx: &mut Context<Self>) {
        let existing = self.last_chat;
        self.snapshot(cx);
        let i = if let Some(existing) = existing.filter(|&i| {
            let t = &self.book.threads[i];
            !new || (t.turns.is_empty() && t.draft.is_empty() && t.project.is_none())
        }) {
            existing
        } else {
            self.book.threads.push(Thread::default());
            self.book.threads.len() - 1
        };
        self.go(Page::Chat(i), w, cx)
    }
    fn picker(
        &mut self,
        directory: bool,
        thread: Option<usize>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: !directory,
            directories: directory,
            multiple: false,
            prompt: Some("Choose".into()),
        });
        cx.spawn_in(w, async move |weak, cx| {
            let result = paths.await;
            let _ = weak.update_in(cx, |s, w, cx| {
                match result {
                    Ok(Ok(Some(p))) if !p.is_empty() => {
                        if let Some(i) = thread {
                            if !s.busy() && s.book.threads[i].project.is_none() {
                                s.book.threads[i].project = Some(p[0].clone());
                                s.book.threads[i].agent = true;
                                s.save();
                            }
                        } else {
                            s.import(p[0].clone(), w, cx)
                        }
                    }
                    Ok(Err(e)) => s.notice = format!("File picker failed. {e}"),
                    _ => (),
                }
                cx.notify()
            });
        })
        .detach()
    }

    // The worker never owns a GPUI entity. Cancelled jobs cannot publish later events.
    fn task<F: Future<Output = Result<Event>> + Send + 'static>(
        &mut self,
        label: &str,
        thread: Option<usize>,
        run: impl FnOnce(Sender<Event>) -> F,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.job.is_some() || self.book.threads.iter().any(Thread::waiting) {
            self.notice = "Finish the current job or review the tool request first.".into();
            return;
        }
        self.notice.clear();
        self.serial += 1;
        let id = self.serial;
        let (tx, rx) = async_channel::unbounded();
        let fut = run(tx.clone());
        let abort = self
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
            thread,
            abort,
        });
        cx.spawn_in(w, async move |weak, cx| {
            while let Ok(ev) = rx.recv().await {
                let ok = weak.update_in(cx, |s, w, cx| {
                    if s.job.as_ref().map(|j| j.id) != Some(id) {
                        return false;
                    }
                    let last = !matches!(ev, Event::Progress(_) | Event::Delta(_));
                    if last {
                        s.job = None;
                    }
                    s.event(ev, thread, w, cx);
                    cx.notify();
                    !last
                });
                if !matches!(ok, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
        cx.notify()
    }
    fn event(&mut self, ev: Event, thread: Option<usize>, w: &mut Window, cx: &mut Context<Self>) {
        let stick = self.scroll.max_offset().height + self.scroll.offset().y < px(65.);
        self.last_active = Instant::now();
        match ev {
            Event::Progress(label) => {
                self.job.as_mut().unwrap().label = label;
                return;
            }
            Event::Delta(t) => {
                let i = thread.unwrap();
                self.book.threads[i].current().reply.push_str(&t);
                if self.page == Page::Chat(i) && stick {
                    self.scroll.scroll_to_bottom()
                }
                return;
            }
            Event::Unloaded => self.refresh(cx),
            Event::Awake(e, i, text) => {
                self.engine = Some(e);
                self.refresh(cx);
                // A draft can change while loading. Never send a replacement
                // or submit the original text to a different conversation.
                if self.page == Page::Chat(i) && self.input.read(cx).value().trim() == text {
                    self.send(i, w, cx);
                } else {
                    self.notice = "Model ready. Review your draft before sending.".into();
                }
            }
            Event::Imported(m) => {
                let i = self.book.insert(m);
                self.selected = None;
                self.remote.clear();
                if self.page == Page::Setup(i) {
                    self.switch(Page::Setup(i), w, cx)
                } else {
                    self.go(Page::Setup(i), w, cx)
                }
            }
            Event::Hub(list) => {
                self.remote = list;
                self.go(Page::Add, w, cx)
            }
            Event::Servers(servers) => self.servers = servers,
            Event::Ready(e, trial, mode) => {
                if let Some(t) = trial {
                    self.notice = if t.cache {
                        "All three answers matched. Prompt caching enabled."
                    } else {
                        "Original settings retained. See Compare for details."
                    }
                    .into();
                    self.book.trials.retain(|old| old.config != t.config);
                    self.book.trials.push(t)
                } else if mode == Load::Original
                    && let Some(cfg) = &e.config
                {
                    for t in &mut self.book.trials {
                        if t.config == *cfg {
                            t.cache = false;
                        }
                    }
                }
                self.activate(e, w, cx)
            }
            Event::Failed(msg) => {
                if let Some(i) = thread {
                    let turn = self.book.threads[i].current();
                    turn.status = "Stopped".into();
                    if let Some(step) = turn.steps.last_mut().filter(|s| s.output.is_empty()) {
                        step.output = msg.clone()
                    }
                } else {
                    self.refresh(cx);
                }
                self.notice = msg;
                self.save();
                return;
            }
            Event::Answer(reply, stats) => {
                let t = &mut self.book.threads[thread.unwrap()];
                t.usage = stats.total;
                if stats.limited {
                    self.notice = "Reply limit reached. Send “continue” to keep going here.".into();
                }
                t.current().status = if stats.limited {
                    "Length limit"
                } else {
                    "Done"
                }
                .into();
                t.current().stats = Some(stats);
                t.current().reply = reply;
            }
            Event::Ask(step) => {
                let i = thread.unwrap();
                let t = &mut self.book.threads[i];
                t.usage = step.usage;
                t.current().steps.push(step);
                t.current().status = "Needs you".into();
                self.save();
                if self.page == Page::Chat(i) {
                    self.scroll.scroll_to_bottom()
                }
                return;
            }
            Event::Ran(mut step) => {
                let i = thread.unwrap();
                let t = &mut self.book.threads[i];
                if step.call.tool == "write" && !step.applied && step.output.is_empty() {
                    step.output = match t.project.as_deref() {
                        Some(path) if t.agent && t.rules.write == Policy::Allow => {
                            tools::apply(path, &mut step).unwrap_or_else(|e| format!("Failed. {e}"))
                        }
                        _ => "Failed. File permission changed. No file saved.".into(),
                    };
                }
                t.usage = step.usage;
                let turn = t.current();
                if turn.steps.last().is_some_and(|s| s.output.is_empty()) {
                    turn.steps.pop();
                }
                turn.steps.push(step);
                if let Some(reply) = turn.steps.last().and_then(Step::direct_result) {
                    turn.reply = reply;
                    turn.status = "Done".into();
                    self.save();
                    self.next(w, cx);
                    if self.page == Page::Chat(i) {
                        self.scroll.scroll_to_bottom()
                    }
                    return;
                }
                self.save();
                self.infer(i, w, cx);
                return;
            }
        }
        if thread.is_some_and(|i| self.page == Page::Chat(i)) && stick {
            self.scroll.scroll_to_bottom()
        }
        self.save();
        if thread.is_some() {
            self.next(w, cx)
        }
    }
    fn cancel(&mut self) {
        if let Some(j) = self.job.take() {
            j.abort.abort();
            if let Some(i) = j.thread {
                let t = self.book.threads[i].current();
                t.status = "Stopped".into();
                if let Some(s) = t.steps.last_mut().filter(|s| s.output.is_empty()) {
                    s.output = "Stopped".into()
                }
            }
        }
    }
    fn stop(&mut self) {
        self.cancel();
        self.notice = if self.queue.is_empty() {
            "Stopped."
        } else {
            "Stopped. Queued messages are paused."
        }
        .into();
        self.save()
    }
    fn import(&mut self, path: PathBuf, w: &mut Window, cx: &mut Context<Self>) {
        self.task(
            "Reading GGUF",
            None,
            move |tx| async move {
                let path = std::path::absolute(path)?;
                import_verified(&tx, &path)
            },
            w,
            cx,
        )
    }
    fn resolve(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        let url = self.url.read(cx).value().trim().to_owned();
        if std::path::Path::new(&url).is_absolute() {
            self.import(url.into(), w, cx);
            return;
        }
        self.remote.clear();
        self.task(
            "Checking Hugging Face",
            None,
            move |_| async move { Ok(Event::Hub(hub::resolve(&url).await?)) },
            w,
            cx,
        );
    }
    fn download(&mut self, i: usize, w: &mut Window, cx: &mut Context<Self>) {
        let plan = self.remote[i].clone();
        let home = self.home.clone();
        if let Some(old) = self.book.models.iter().find(|m| plan.matches(m)) {
            self.import(old.path.clone(), w, cx);
            return;
        }
        self.task(
            "Starting download",
            None,
            move |tx| async move {
                let mut p = 0;
                let file = plan
                    .fetch(&home, |n, t| progress(&tx, "Downloading", &mut p, n, t))
                    .await?;
                import_verified(&tx, &file)
            },
            w,
            cx,
        )
    }
    fn connect(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        let port = self.port.read(cx).value().trim().parse::<u16>();
        self.servers.clear();
        self.task(
            "Looking for local models",
            None,
            move |_| async move {
                Ok(Event::Servers(
                    Engine::connect(port.context("Enter a port number")?).await?,
                ))
            },
            w,
            cx,
        )
    }
    fn busy(&self) -> bool {
        self.job.is_some()
            || self.book.threads.iter().any(Thread::waiting)
            || !self.queue.is_empty()
    }
    fn activate(&mut self, e: Engine, w: &mut Window, cx: &mut Context<Self>) {
        if self.busy() {
            self.notice = "Finish pending turns before changing the model.".into();
            return;
        }
        self.last_active = Instant::now();
        self.engine = Some(e);
        self.refresh(cx);
        if let Some(i) = self.resume.take() {
            self.go(Page::Chat(i), w, cx)
        } else {
            self.thread(true, w, cx)
        }
    }
    fn toggle_cooling(&mut self, _: &mut Window, _: &mut Context<Self>) {
        if let Err(err) = model::toggle_storage_pacing() {
            self.notice = err.to_string();
        }
    }
    fn unload(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.busy() {
            self.notice = "Finish pending work before unloading the model.".into()
        } else if let Some(e) = self.engine.take() {
            self.task(
                "Unloading model",
                None,
                move |_| async move {
                    e.release().await?;
                    Ok(Event::Unloaded)
                },
                w,
                cx,
            );
        }
    }
    fn start(&mut self, i: usize, mode: Load, w: &mut Window, cx: &mut Context<Self>) {
        if cfg!(windows) && self.device.backend == WindowsBackend::Auto {
            self.notice = "Checking available GPU backends. Try again in a moment.".into();
            return;
        }
        if self.busy() {
            self.notice = "Finish pending turns before changing the model.".into();
            return;
        }
        let cfg = Config {
            ram_limit_gib: self.book.ram_limit_gib,
            backend: self.device.backend,
            model: self.book.models[i].clone(),
            ctx: self.ctx,
            gpu: self.gpu,
            slots: self.plan(i).slots,
        };
        let home = self.home.clone();
        if cfg.model.unified
            && self
                .engine
                .as_ref()
                .is_some_and(|e| !e.stopped() && e.config.as_ref() == Some(&cfg))
        {
            self.activate(self.engine.clone().unwrap(), w, cx);
            return;
        }
        if (!cfg.model.unified || cfg.ram_limit_gib != 0)
            && let Err(e) = Engine::check(
                &cfg.model,
                &self.setup_device(),
                self.ctx,
                self.gpu,
                cfg.slots,
            )
        {
            self.notice = e.to_string();
            return;
        }
        let saved = self.book.trials.iter().find(|t| t.config == cfg).cloned();
        let active = self.engine.take();
        self.notice.clear();
        self.task(
            "Starting local worker",
            None,
            move |tx| async move {
                let update = |s: &str| {
                    let _ = tx.try_send(Event::Progress(s.into()));
                };
                let active=match active {
                    Some(e) if !e.stopped() && e.config.as_ref()==Some(&cfg)=>Some(e),
                    Some(e)=>{update("Unloading previous model");e.release().await?;None},
                    None=>None,
                };
                let e = match active {
                    Some(engine) => engine,
                    None => Engine::start(cfg, &home, |s| {
                        ensure!(!tx.is_closed(),"Cancelled");
                        update(s);
                        Ok(())
                    }).await?,
                };
                if mode == Load::Reopen {
                    ensure!(
                        saved.is_some_and(|t| t.device == e.device && t.build == e.build),
                        "Hardware, driver or worker changed. Use Recheck before restoring the profile."
                    );
                }
                let trial = if mode == Load::Compare {
                    Some(e.compare(update).await?)
                } else {
                    None
                };
                Ok(Event::Ready(e, trial, mode))
            },
            w,
            cx,
        )
    }
    fn send(&mut self, i: usize, w: &mut Window, cx: &mut Context<Self>) {
        let text = self.input.read(cx).value().trim().to_owned();
        if text.is_empty() {
            return;
        }
        if self.engine.is_none() {
            self.resume = Some(i);
            self.go(
                if self.book.models.is_empty() {
                    Page::Add
                } else {
                    Page::Library
                },
                w,
                cx,
            );
            return;
        }
        let current = &self.book.threads[i];
        let engine = self.engine.as_ref().unwrap();
        if engine.config.is_none()
            && !current.turns.is_empty()
            && current.identity != engine.identity()
        {
            self.menu = Menu::ConfirmServer;
            return;
        }
        if self.job.as_ref().is_some_and(|j| j.thread.is_none()) {
            self.notice = "Wait for setup to finish.".into();
            return;
        }
        let kib = if engine.dflash() && engine.ctx == crate::mosaic::LONG && !current.agent {
            512
        } else {
            32
        };
        if text.len() > kib * 1024 {
            self.notice = format!("Use a message of at most {kib} KiB.").into();
            return;
        }
        if engine.sleeping() {
            let previous = engine.clone();
            let home = self.home.clone();
            self.task(
                "Waking Mosaic",
                None,
                move |tx| async move {
                    let cfg = previous.config.clone().context("Missing model settings")?;
                    previous.release().await?;
                    let e = Engine::start(cfg, &home, |label| {
                        ensure!(!tx.is_closed(), "Cancelled");
                        let _ = tx.try_send(Event::Progress(label.into()));
                        Ok(())
                    })
                    .await?;
                    Ok(Event::Awake(e, i, text))
                },
                w,
                cx,
            );
            return;
        }
        self.input.update(cx, |a, cx| a.set_value("", w, cx));
        self.book.threads[i].draft.clear();
        if self.book.threads[i].waiting() {
            let turn = self.book.threads[i].current();
            turn.status = "Redirected".into();
            turn.steps.last_mut().unwrap().output = "Declined by user".into();
            self.queue.push_front((i, text))
        } else {
            self.queue.push_back((i, text))
        }
        self.next(w, cx)
    }
    fn next(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() || self.book.threads.iter().any(Thread::waiting) {
            return;
        }
        let Some(e) = &self.engine else { return };
        let Some((i, text)) = self.queue.pop_front() else {
            return;
        };
        let t = &mut self.book.threads[i];
        t.identity = e.identity();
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
                model: e.name.clone(),
                ..Default::default()
            })
        }
        if self.page == Page::Chat(i) {
            self.scroll.scroll_to_bottom()
        }
        self.save();
        self.infer(i, w, cx)
    }
    fn infer(&mut self, i: usize, w: &mut Window, cx: &mut Context<Self>) {
        let t = &self.book.threads[i];
        if t.last().steps.len() >= 8 {
            self.book.threads[i].current().status = "Step limit".into();
            self.notice = "Eight tool steps reached. Review the results before continuing.".into();
            self.save();
            return;
        }
        let e = self.engine.clone().unwrap();
        let cache = self.book.cache(&e);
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
        self.task(
            "Generating",
            Some(i),
            move |tx| async move {
                let (mut messages, schema) = prompt?;
                for attempt in 0..3 {
                    let (output, stats) = e.stream(messages.clone(), cache, schema.clone(), |s| {
                        if schema.is_none() {
                            let _ = tx.try_send(Event::Delta(s));
                        }
                    }).await?;
                    if schema.is_some() && stats.limited {
                        ensure!(attempt == 0, "The proposed change was too long. No partial action ran. Ask for one smaller file at a time.");
                        messages.push(serde_json::json!({"role":"user","content":"The previous object exceeded the reply limit. Return one short complete action. For code, write one minimal file under 1500 tokens."}));
                        continue;
                    }
                    if schema.is_none() {
                        return Ok(Event::Answer(output, stats));
                    }
                    let call = match tools::parse(&output, &rules, root.is_some()) {
                        Ok(c) => c,
                        Err(err) if attempt < 2 => {
                            let correction = format!("Invalid call. {err}. Return a valid object.");
                            messages.push(serde_json::json!({"role":"user","content":correction}));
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
                        // Commit on the UI event that stores the undo record.
                        return Ok(Event::Ran(step));
                    }
                    step.output = tools::run(root.as_deref(), &mut step)
                        .await
                        .unwrap_or_else(|e| format!("Failed. {e}"));
                    return Ok(Event::Ran(step));
                }
                unreachable!()
            },
            w,
            cx,
        )
    }
    fn decide(&mut self, i: usize, allow: bool, w: &mut Window, cx: &mut Context<Self>) {
        if self.job.is_some() || !self.book.threads[i].waiting() {
            return;
        }
        let t = &mut self.book.threads[i];
        let mut step = t.last().steps.last().unwrap().clone();
        let root = t.project.clone();
        if !allow || t.rules.policy(&step.call.tool, root.is_some()) == Policy::Off {
            t.current().steps.last_mut().unwrap().output = "Declined by user".into();
            t.current().status = "Declined".into();
            self.save();
            self.next(w, cx);
            return;
        }
        t.current().status = "Working".into();
        if step.call.tool == "write" {
            // Keep approval, atomic replacement and its undo record in one UI transaction.
            step.output = tools::apply(root.as_deref().unwrap(), &mut step)
                .unwrap_or_else(|e| format!("Failed. {e}"));
            self.event(Event::Ran(step), Some(i), w, cx);
            return;
        }
        self.task(
            "Running tool",
            Some(i),
            move |_| async move {
                step.output = tools::run(root.as_deref(), &mut step)
                    .await
                    .unwrap_or_else(|e| format!("Failed. {e}"));
                Ok(Event::Ran(step))
            },
            w,
            cx,
        )
    }
    fn undo(&mut self, i: usize, k: usize) {
        if self.busy() {
            self.notice = "Finish all pending work before undoing changes.".into();
            return;
        }
        let t = &mut self.book.threads[i];
        let mut steps = t.turns[k..]
            .iter_mut()
            .flat_map(|t| t.steps.iter_mut())
            .collect::<Vec<_>>();
        let result = tools::undo(t.project.as_ref().unwrap(), &mut steps);
        if let Err(e) = result {
            self.notice = e.to_string()
        } else {
            for u in &mut t.turns[k..] {
                u.status = "Undone".into();
            }
            self.notice = "File edits undone. Later results are out of date.".into()
        }
        self.menu = Menu::None;
        self.save()
    }
}
fn import_verified(tx: &Sender<Event>, path: &std::path::Path) -> Result<Event> {
    let m = model::inspect_with_status(path, |status| {
        ensure!(!tx.is_closed(), "Cancelled");
        let _ = tx.try_send(Event::Progress(status.into()));
        Ok(())
    })?;
    Ok(Event::Imported(m))
}
fn progress(tx: &Sender<Event>, label: &str, last: &mut u64, n: u64, total: u64) -> Result<()> {
    ensure!(!tx.is_closed(), "Cancelled");
    let p = n * 100 / total;
    if p != *last {
        *last = p;
        let _ = tx.try_send(Event::Progress(format!("{label}  {p}%")));
    }
    Ok(())
}
