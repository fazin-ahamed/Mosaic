use super::*;

fn meter(label: &'static str, icon: &'static str, bank: Bank, fill: u32, pale: Hsla) -> Div {
    let over = bank.over();
    let base = (bank.base as f32 / bank.budget.max(1) as f32).min(1.);
    let ctx = (bank.share() - base).clamp(0., 1. - base);
    let mut bar = row()
        .gap(px(2.))
        .mt(px(9.))
        .rounded(px(4.))
        .overflow_hidden()
        .bg(white().opacity(0.14))
        .h(px(8.))
        .child(
            div()
                .h_full()
                .w(relative(if over { 1. } else { base }))
                .bg(color(if over { 0xffb450 } else { fill })),
        );
    if ctx > 0. {
        bar = bar.child(div().h_full().w(relative(ctx)).bg(white()));
    }
    col()
        .mt(px(20.))
        .child(
            row()
                .gap_2()
                .h(px(22.))
                .child(ico(icon, 15., pale))
                .child(txt(label, 13., white()).font_weight(FontWeight::MEDIUM))
                .child(spacer())
                .child(
                    row()
                        .gap_1()
                        .child(bold(
                            format!("{:.1}", bank.need() as f64 / GIB as f64),
                            15.,
                            if over { color(0xffcf8f) } else { white() },
                        ))
                        .child(txt(
                            format!("/ {:.1} GiB", bank.budget as f64 / GIB as f64),
                            13.,
                            pale,
                        )),
                ),
        )
        .child(bar)
}

pub(super) fn segment_group(p: Ink) -> Div {
    row()
        .flex_none()
        .gap_0()
        .p(px(3.))
        .rounded(px(10.))
        .bg(p.side)
        .border_1()
        .border_color(p.line)
}
pub(super) fn choice(
    p: Ink,
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    icon: &'static str,
    active: bool,
    cx: &Context<Studio>,
    select: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
) -> Stateful<Div> {
    let shade = if active { p.fg } else { p.sub };
    click(id, p.hover, cx, select)
        .h(px(32.))
        .rounded(px(7.))
        .gap(px(7.))
        .justify_center()
        .when(active, |b| {
            b.border_1()
                .border_color(p.edge)
                .bg(if p.light { white() } else { color(0x2a2e36) })
                .shadow_sm()
        })
        .when(!icon.is_empty(), |b| {
            b.child(ico(icon, 15., if active { p.mark() } else { shade }))
        })
        .child(txt(label, 13., shade).font_weight(FontWeight::MEDIUM))
}

fn setting(
    p: Ink,
    title: &'static str,
    hint: impl Into<SharedString>,
    control: Div,
    stack: bool,
) -> Div {
    let labels = if stack {
        row()
            .w_full()
            .child(bold(title, 14., p.fg))
            .child(spacer())
            .child(txt(hint.into(), 12.5, p.muted))
    } else {
        p.pair(title, hint)
    };
    (if stack {
        col().py_3().gap_2()
    } else {
        row().gap_4().min_h(px(70.))
    })
    .pl(px(18.))
    .pr(px(14.))
    .child(labels)
    .child(control)
}

pub(super) fn dock(content: Div, compact: bool, p: Ink) -> Div {
    row()
        .flex_none()
        .justify_center()
        .bg(p.base)
        .border_t_1()
        .border_color(p.line)
        .child(
            content
                .min_h(px(72.))
                .py_3()
                .px(px(if compact { 24. } else { 32. }))
                .w_full()
                .max_w(px(968.)),
        )
}

impl Studio {
    pub(in crate::app) fn plan(&self, i: usize) -> Plan {
        Plan::new(
            &self.book.models[i],
            &self.setup_device(),
            self.ctx,
            self.gpu,
            self.goal,
        )
    }
    fn hero(&self, i: usize, p: Ink, compact: bool, w: &mut Window, cx: &mut Context<Self>) -> Div {
        let m = &self.book.models[i];
        let plan = self.plan(i);
        let over = plan.ram.over() || plan.gpu.is_some_and(Bank::over);
        let missing = !crate::native::ENABLED && m.unified && self.device.sm != "8.6";
        let issue = Engine::check(m, &self.setup_device(), self.ctx, self.gpu, plan.slots).err();
        let loaded = self
            .engine
            .as_ref()
            .filter(|e| !e.stopped())
            .and_then(|e| e.config.as_ref())
            .is_some_and(|c| {
                c.backend == self.device.backend
                    && c.ram_limit_gib == self.book.ram_limit_gib
                    && c.model == *m
                    && c.ctx == self.ctx
                    && c.gpu == self.gpu
                    && c.slots == plan.slots
            });
        let (headline, copy) = if loaded {
            (
                "Ready to chat",
                format!("Loaded with a {}K window.", self.ctx / 1024),
            )
        } else if missing {
            (
                "Check placement",
                "Mosaic needs a compatible CUDA device.".to_owned(),
            )
        } else if over {
            let (bank, kind) = if let Some(gpu) = plan.gpu.filter(|b| b.over()) {
                (gpu, "VRAM")
            } else {
                (plan.ram, "RAM")
            };
            let missing = if m.unified && !crate::native::ENABLED {
                let ring = crate::mosaic::Ring::new(self.ctx, plan.slots);
                if kind == "RAM" {
                    bank.need() - bank.budget
                } else {
                    ring.min_gpu().saturating_sub(self.setup_device().gpu_free)
                }
            } else {
                bank.need() - bank.budget
            };
            (
                "Over budget",
                format!(
                    "Needs {:.1} GiB more {}.",
                    missing as f64 / GIB as f64,
                    kind
                ),
            )
        } else if issue.is_some() {
            (
                "Check requirements",
                "Review the launch requirements below.".to_owned(),
            )
        } else {
            (
                "Within budget",
                format!("{}K context  ·  Estimate / worker budget", self.ctx / 1024),
            )
        };
        let warn = over || missing || issue.is_some();
        let pale = color(if p.light { 0xd3dfff } else { 0xbccdff });
        let mut info = col()
            .w(relative(if compact { 0.44 } else { 0.41 }))
            .flex_none()
            .child(
                row()
                    .gap(px(10.))
                    .child(ico(
                        if warn { "circle-alert" } else { "circle-check" },
                        24.,
                        color(if warn { 0xffc477 } else { 0x8ff0d2 }),
                    ))
                    .child(
                        bold(headline, if compact { 20. } else { 24. }, white())
                            .line_height(px(30.)),
                    ),
            )
            .child(txt(copy, 13., pale).mt(px(7.)));
        if let Some(bank) = plan.gpu {
            info = info.child(meter("GPU budget", "cpu", bank, 0x7fadff, pale));
        }
        info = info.child(meter(
            "RAM budget",
            "memory-stick",
            plan.ram,
            0x52d9de,
            pale,
        ));
        info = info.child(
            txt(
                format!(
                    "{:.1} GiB installed  ·  {:.1} GiB available",
                    self.device.total as f64 / GIB as f64,
                    self.device.free as f64 / GIB as f64,
                ),
                12.,
                pale,
            )
            .mt(px(9.)),
        );
        let mut key = row().mt(px(14.)).gap_4();
        for (label, shade) in [
            (
                "Model",
                color(if plan.gpu.is_some() {
                    0x7fadff
                } else {
                    0x52d9de
                }),
            ),
            ("Context", white()),
            ("Free", white().opacity(0.15)),
        ] {
            key = key.child(
                row()
                    .gap(px(6.))
                    .child(div().size(px(9.)).rounded(px(2.5)).bg(shade))
                    .child(txt(label, 12., pale)),
            );
        }
        let (start, end) = if p.light {
            (0x153a9f, 0x2252d8)
        } else {
            (0x0d2263, 0x17389c)
        };
        row()
            .relative()
            .flex_none()
            .w_full()
            .min_h(px(if compact { 276. } else { 300. }))
            .px(px(if compact { 24. } else { 32. }))
            .py(px(24.))
            .rounded(px(18.))
            .overflow_hidden()
            .bg(linear_gradient(
                118.,
                linear_color_stop(color(start), 0.),
                linear_color_stop(color(end), 0.78),
            ))
            .border_1()
            .border_color(white().opacity(0.12))
            .child(map::field(plan, !self.book.no_motion, compact, w, cx))
            .child(info.child(key))
            .child(
                click("explain-map", white().opacity(0.1), cx, move |s, w, cx| {
                    s.go(Page::Memory(i), w, cx)
                })
                .absolute()
                .right(px(11.))
                .bottom(px(9.))
                .h(px(32.))
                .px(px(10.))
                .child(ico("info", 14., pale))
                .child(txt("Memory map", 12., pale).font_weight(FontWeight::MEDIUM)),
            )
    }

    pub(super) fn setup(
        &self,
        i: usize,
        p: Ink,
        compact: bool,
        stack: bool,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let m = &self.book.models[i];
        let mut metadata = row().gap(px(14.));
        for (icon, label) in [
            ("layers", m.quant.clone()),
            ("file-box", file_count(m)),
            ("hard-drive", disk_size(m.bytes)),
        ] {
            metadata = metadata.child(
                row()
                    .gap(px(6.))
                    .child(ico(icon, 14., p.muted))
                    .child(txt(label, 13., p.sub)),
            );
        }
        let title = row()
            .gap_4()
            .mb_2()
            .child(tile(glyph(m), 52.))
            .child(
                col()
                    .flex_1()
                    .gap_1()
                    .child(heading(model_name(m), p).truncate())
                    .child(metadata),
            )
            .child(p.btn(
                "local-files",
                "folder-open",
                "Local files",
                false,
                cx,
                move |s, w, cx| s.go(Page::Files(i), w, cx),
            ));
        let mut ctx = segment_group(p);
        let levels = [2048, 4096, 8192, 16384, 32768, 65536, crate::mosaic::LONG];
        for n in levels
            .into_iter()
            .filter(|&n| n <= m.limit && if m.unified { n >= 8192 } else { n <= 65536 })
        {
            ctx = ctx.child(
                choice(
                    p,
                    format!("ctx{n}"),
                    format!("{}K", n / 1024),
                    "",
                    self.ctx == n,
                    cx,
                    move |s, _, _| {
                        s.ctx = n;
                        if (s.goal == Goal::DFlash && !crate::engine::has_draft_worker(n))
                            || (n == crate::mosaic::LONG && s.goal == Goal::Speed)
                        {
                            s.goal = Goal::Balanced;
                        }
                        s.update_placement();
                    },
                )
                .when_else(stack, |d| d.flex_1(), |d| d.w(px(57.6))),
            );
        }
        let mut priorities = segment_group(p);
        let can_draft = m.unified && crate::engine::has_draft_worker(self.ctx);
        let drafting = can_draft && self.goal == Goal::DFlash;
        let paged = drafting && self.plan(i).slots == crate::mosaic::PAGED;
        for (g, label, icon) in [
            (Goal::Balanced, "Balanced", "scale"),
            (Goal::Speed, "Speed", "zap"),
            (
                Goal::Desktop,
                if m.unified {
                    "Low RAM"
                } else {
                    "Keep apps open"
                },
                "app-window",
            ),
            (Goal::DFlash, "DFlash2", "layers"),
        ] {
            if (crate::native::ENABLED && m.unified && !matches!(g, Goal::Balanced | Goal::DFlash))
                || (g == Goal::DFlash && !can_draft)
                || (m.unified && self.ctx == crate::mosaic::LONG && g == Goal::Speed)
            {
                continue;
            }
            priorities = priorities.child(
                choice(
                    p,
                    label,
                    label,
                    icon,
                    self.goal == g && self.automatic,
                    cx,
                    move |s, _, _| {
                        s.goal = g;
                        s.automatic = true;
                        s.update_placement();
                    },
                )
                .when_else(
                    stack,
                    |d| d.flex_1(),
                    |d| d.w(px(if can_draft { 110. } else { 147. })),
                ),
            );
        }
        let goal_hint = match self.goal {
            _ if !self.automatic => "Manual execution",
            Goal::Balanced if m.unified && crate::native::ENABLED => "Load weights on demand",
            Goal::Balanced if m.unified => "Default expert cache",
            Goal::Speed if m.unified => "Larger cache · Uses more RAM",
            Goal::Balanced => "Speed and headroom",
            Goal::Speed => "Prefer GPU placement",
            Goal::Desktop if m.unified => "6 GiB GPU budget · More disk reads",
            Goal::Desktop => "Leave more VRAM free",
            Goal::DFlash if paged => "CUDA verifier · Adaptive expert cache",
            Goal::DFlash if self.plan(i).slots == crate::mosaic::DFLASH => {
                "CUDA verifier · Resident experts"
            }
            Goal::DFlash => "Experimental · Greedy chat",
        };
        let engine = if drafting {
            "Mosaic · DFlash2"
        } else if crate::native::ENABLED && self.gpu {
            self.device.backend.label()
        } else if m.unified {
            "Mosaic · Expert cache"
        } else if self.gpu {
            "CUDA · Standard"
        } else {
            "CPU · Standard"
        };
        let dev = self.setup_device();
        let cap = self.book.ram_limit_gib;
        let max = (dev.total / GIB)
            .saturating_sub(if crate::native::ENABLED { 2 } else { 10 })
            .max(2) as u32;
        let start = if cap == 0 {
            dev.ram_cap().div_ceil(GIB) as u32
        } else {
            cap
        }
        .clamp(2, max);
        let update = |value: u32| {
            move |s: &mut Studio, _: &mut Window, _: &mut Context<Studio>| {
                s.book.ram_limit_gib = value;
                s.update_placement();
                s.save();
            }
        };
        let limit = segment_group(p)
            .child(choice(p, "ram-auto", "Auto", "", cap == 0, cx, update(0)).w(px(64.)))
            .child(
                choice(
                    p,
                    "ram-less",
                    "−",
                    "",
                    false,
                    cx,
                    update(start.saturating_sub(1).max(2)),
                )
                .w(px(36.)),
            )
            .child(
                choice(
                    p,
                    "ram-value",
                    if cap == 0 {
                        format!("{:.1} GiB", dev.ram_cap() as f64 / GIB as f64)
                    } else {
                        format!("{start} GiB")
                    },
                    "",
                    cap != 0,
                    cx,
                    update(start),
                )
                .w(px(76.)),
            )
            .child(
                choice(
                    p,
                    "ram-more",
                    "+",
                    "",
                    false,
                    cx,
                    update((start + 1).min(max)),
                )
                .w(px(36.)),
            );
        let hint = if crate::native::ENABLED {
            "On next load · Checks worker RAM every 250 ms".to_owned()
        } else {
            format!(
                "Next load · Up to {:.1} GiB · 80% working budget",
                dev.ram_cap() as f64 / GIB as f64
            )
        };
        let mut controls = p
            .card()
            .child(setting(
                p,
                "Context window",
                format!("{} tokens, including reply", thousands(self.ctx)),
                ctx,
                stack,
            ))
            .child(p.divider())
            .child(setting(p, "Optimize for", goal_hint, priorities, stack))
            .child(p.divider())
            .child(setting(p, "Worker RAM limit", hint, limit, stack))
            .child(p.divider())
            .when(m.unified && self.goal == Goal::Desktop, |d| d.child(txt("Experts load from disk on demand. This frees RAM for other apps and can slow down replies.",13.,p.sub).line_height(px(20.)).px_4().py_3()).child(p.divider()))
            .when(!m.unified, |d| d.child(txt("This model uses standard GGUF decoding. The bundled DFlash2 draft needs Qwen4 35B A3B Unified.",13.,p.sub).line_height(px(20.)).px_4().py_3()).child(p.divider()))
            .when(paged, |d|d.child(txt("Mosaic uses spare RAM to cache experts and free up GPU memory. Your RAM limit still applies. “Disk reads” means some weights load on demand, which can slow replies.",13.,p.sub).line_height(px(20.)).px_4().pt_3()))
            .when(drafting, |d| d.child(txt("The model checks up to three draft tokens at a time. Answers can differ from Balanced. Tools use this same model session.",13.,p.sub).line_height(px(20.)).px_4().py_3()).child(p.divider()))
            .child(
                click("advanced", p.hover, cx, |s, _, _| {
                    s.advanced = !s.advanced;
                    if s.advanced {
                        s.scroll.scroll_to_bottom()
                    }
                })
                .h(px(52.))
                .rounded_none()
                .gap_3()
                .px(px(18.))
                .child(ico("sliders-horizontal", 18., p.muted))
                .child(bold("Advanced", 14., p.fg))
                .child(spacer())
                .child(txt(engine, 12., p.muted))
                .child(ico(
                    if self.advanced {
                        "chevron-up"
                    } else {
                        "chevron-down"
                    },
                    17.,
                    p.muted,
                )),
            );
        if self.advanced {
            let mut details = col().p_4().gap_3();
            if drafting {
                details=details.child(bold(format!("Mosaic {} · DFlash2 · {}K",self.device.backend.label(),self.ctx/1024),14.,p.fg))
                    .child(txt("Each step uses the full target vocabulary and all eight selected experts. Sampling and prompt caching are off.",13.,p.sub));
            } else if m.unified && self.goal == Goal::Desktop {
                details=details.child(bold("Mosaic CUDA · Low RAM",14.,p.fg))
                    .child(txt("The CPU reads mapped experts as needed. No expert bank is pinned in system RAM.",13.,p.sub));
            } else if m.unified && crate::native::ENABLED {
                details=details.child(bold(format!("Mosaic · {}",self.device.backend.label()),14.,p.fg))
                    .child(txt("The native worker maps the original files and reads lookup rows on demand. Drafting is off.",13.,p.sub));
            } else if m.unified {
                let slots = self.plan(i).slots;
                let layers = crate::mosaic::Ring::new(self.ctx, slots).layers;
                details=details.child(bold(format!("Mosaic CUDA  ·  {layers} layers × {slots} expert slots"),14.,p.fg))
                    .child(txt("Mosaic keeps frequently used experts on the GPU and reads lookup rows as needed. Drafting is off.",13.,p.sub));
            } else {
                let mut mode = segment_group(p);
                for (gpu, label) in [(false, "CPU"), (true, self.device.backend.label())] {
                    if gpu && self.device.gpu.is_empty() {
                        continue;
                    }
                    mode = mode.child(
                        choice(p, label, label, "", gpu == self.gpu, cx, move |s, _, _| {
                            s.automatic = false;
                            s.gpu = gpu;
                        })
                        .w(px(78.)),
                    );
                }
                details=details.child(row().child(p.pair("Execution","Override automatic placement for this model.")).child(mode))
                    .child(txt("Mosaicify checks three answers with and without prompt caching. Only matching tokens, text and stop reasons qualify.",13.,p.sub))
                    .child(row().child(p.btn("original","play","Use original",false,cx,move|s,w,cx|s.start(i,Load::Original,w,cx)))
                        .child(p.btn("results","chart-no-axes-column","Compare",false,cx,|s,w,cx|s.go(Page::Compare,w,cx))));
            }
            controls = controls.child(p.divider()).child(details);
        }
        let mut body = col()
            .gap_4()
            .child(title)
            .child(self.hero(i, p, compact, w, cx))
            .child(controls);
        if let Err(error) = Engine::check(
            m,
            &self.setup_device(),
            self.ctx,
            self.gpu,
            self.plan(i).slots,
        ) {
            body = body.child(
                row()
                    .gap_2()
                    .child(ico("circle-alert", 16., p.warn))
                    .child(txt(error.to_string(), 13., p.sub).flex_1()),
            );
        }
        body
    }
    pub(super) fn setup_footer(&self, i: usize, p: Ink, compact: bool, cx: &Context<Self>) -> Div {
        let m = &self.book.models[i];
        let ok = Engine::check(
            m,
            &self.setup_device(),
            self.ctx,
            self.gpu,
            self.plan(i).slots,
        )
        .is_ok();
        let saved = self.book.trials.iter().any(|t| {
            t.config.backend == self.device.backend
                && t.config.ram_limit_gib == self.book.ram_limit_gib
                && t.config.model == *m
                && t.config.ctx == self.ctx
                && t.config.gpu == self.gpu
        });
        let note = if compact {
            "0 B to download"
        } else {
            "0 B to download · Originals unchanged"
        };
        let mut actions = row()
            .gap_3()
            .child(
                click("files-note", p.hover, cx, move |s, w, cx| {
                    s.go(Page::Files(i), w, cx)
                })
                .h(px(36.))
                .child(ico("shield-check", 16., p.ok))
                .child(txt(note, 13., p.sub)),
            )
            .child(spacer());
        if ok && saved {
            actions = actions.child(p.btn(
                "recheck",
                "rotate-ccw",
                "Recheck",
                false,
                cx,
                move |s, w, cx| s.start(i, Load::Compare, w, cx),
            ));
        }
        let unified = m.unified;
        let title = if self.engine.as_ref().is_some_and(|e| {
            !e.stopped()
                && e.config
                    .as_ref()
                    .is_some_and(|c| c.model == *m && c.ram_limit_gib != self.book.ram_limit_gib)
        }) {
            "Reload & chat"
        } else if m.unified || saved {
            "Open chat"
        } else if ok {
            "Mosaicify & chat"
        } else {
            "Check again"
        };
        dock(
            actions.child(
                p.btn("check", "arrow-right", title, true, cx, move |s, w, cx| {
                    if unified {
                        s.start(i, Load::Mosaic, w, cx)
                    } else if ok {
                        s.start(i, if saved { Load::Reopen } else { Load::Compare }, w, cx)
                    } else {
                        s.refresh(cx)
                    }
                }),
            ),
            compact,
            p,
        )
    }

    pub(super) fn files_page(&self, i: usize, p: Ink, cx: &Context<Studio>) -> Div {
        let m = &self.book.models[i];
        let title = row()
            .gap_4()
            .child(tile(glyph(m), 52.))
            .child(p.title("Local files", format!("{} · {}", model_name(m), m.quant)));
        let mut list = p.card();
        for (k, path) in model::parts(&m.path).unwrap_or_default().iter().enumerate() {
            let meta = path.metadata().ok().filter(|v| v.is_file());
            let name = path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let (size, tag) = match meta {
                Some(ref data) => (disk_size(data.len()), "Found"),
                None => ("File unavailable".to_string(), "Missing"),
            };
            if k != 0 {
                list = list.child(p.divider())
            }
            list = list.child(
                row()
                    .px_5()
                    .py_3()
                    .gap_4()
                    .child(ico("file-box", 20., p.muted))
                    .child(p.pair(name, size))
                    .child(p.badge(
                        tag,
                        if meta.is_some() {
                            "check"
                        } else {
                            "circle-alert"
                        },
                        if meta.is_some() { p.ok } else { p.warn },
                    )),
            );
        }
        let folder = m.path.parent().unwrap_or(&m.path).display().to_string();
        col().gap_6().child(title).child(list)
            .child(col().gap_2().child(bold("Reuse in place",16.,p.fg))
                .child(txt(folder.clone(),13.,p.sub))
                .child(txt(if m.unified {"Both files matched the published hashes. Mosaic uses them here without making a second copy."} else {"Mosaic rechecks the recorded SHA-256 hashes before starting a new worker."},13.,p.sub)))
            .child(row().child(p.btn("copy-path","folder-open","Copy folder path",false,cx,move|s,_,cx|{
                cx.write_to_clipboard(ClipboardItem::new_string(folder.clone()));s.notice="Copied folder path.".into();
            })).child(p.btn("copy-hash","copy","Copy SHA-256",false,cx,move|s,_,cx|{
                cx.write_to_clipboard(ClipboardItem::new_string(s.book.models[i].hashes.join("\n")));s.notice="Copied file hashes.".into();
            })))
    }
    pub(super) fn map_page(&self, i: usize, p: Ink, cx: &Context<Studio>) -> Div {
        let m = &self.book.models[i];
        let plan = self.plan(i);
        let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
        let bank = plan.gpu.unwrap_or(plan.ram);
        let context = if m.unified && crate::native::ENABLED {
            format!(
                "Mixed Q4/Q8 keys and values plus the Q8 index use about {:.2} MiB.",
                mib(bank.context)
            )
        } else if m.unified {
            let cache = crate::mosaic::ContextBytes::for_window(self.ctx);
            format!(
                "{:.2} MiB for mixed Q4/Q8 keys and values plus {:.2} MiB for the Q8 index. The GPU budget rounds up to {:.0} MiB.",
                mib(cache.attention),
                mib(cache.index),
                mib(bank.context)
            )
        } else {
            format!(
                "Estimated FP16 keys and values use {:.2} MiB of {}.",
                mib(bank.context),
                if plan.gpu.is_some() {
                    "GPU memory"
                } else {
                    "system RAM"
                }
            )
        };
        let mut key = p.card();
        for (index, (tile, name, detail)) in [
            (
                map::GPU,
                "Blue is GPU memory",
                "Device allocations for the planned GPU blocks and worker.",
            ),
            (
                map::RAM,
                "Cyan is system RAM",
                if crate::native::ENABLED {
                    "Auto reserves 2 GiB for the system. A manual limit stops the worker when its sampled resident memory exceeds the limit."
                } else {
                    "Studio leaves 10 GiB available for the desktop. The bar shows 80% of the effective worker cap, where Linux starts reclaiming pages. Auto caps the worker at 10 GiB."
                },
            ),
            (map::CONTEXT, "Pale tiles show context", context.as_str()),
            (
                map::FREE,
                "Flat is free",
                "Unused capacity in that memory budget.",
            ),
            (
                map::OVER,
                "Amber is over budget",
                "The estimate exceeds the available budget.",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if index != 0 {
                key = key.child(p.divider())
            }
            key = key.child(
                row()
                    .px_4()
                    .py_3()
                    .gap_4()
                    .child(map::sample(tile))
                    .child(p.pair(name, detail.to_owned())),
            );
        }
        let detail = if m.unified && plan.slots == crate::mosaic::BUNDLED {
            "The estimate includes the DFlash2 draft model. Unified checks each proposal before it appears in chat. Mapped weights can use more memory as you chat.".into()
        } else if m.unified && plan.slots == crate::mosaic::LOW_MEMORY {
            "The worker maps cold experts directly from your files and uses the 6 GiB GPU budget. The RAM estimate is the launch minimum. Linux may keep additional pages in cache up to your cap.".into()
        } else if m.unified && crate::native::ENABLED {
            "This is the minimum to start. The resident part of the mapped model can grow as you chat. Mosaic stops the worker if available memory stays below 2 GiB.".into()
        } else if m.unified && plan.slots == crate::mosaic::PAGED {
            "The launch estimate includes the draft, verifier and a variable expert cache. Missing weights are read from your original files.".into()
        } else if m.unified && plan.slots == crate::mosaic::DFLASH {
            "DFlash2 shares the GPU budget with the verifier. Mosaic splits the original packed experts between RAM and VRAM across all 40 layers.".into()
        } else if m.unified {
            format!(
                "Mosaic maps experts from {} layers into RAM and reuses {} GPU slots per layer. The serial worker also uses about 63 MiB of fixed recurrent state within its base allocation. The lookup table stays on disk.",
                crate::mosaic::Ring::new(self.ctx, plan.slots).layers,
                plan.slots
            )
        } else if crate::native::ENABLED && plan.gpu.is_none() {
            "Weights, context and working space share the system memory budget.".into()
        } else if self.gpu {
            "GPU use includes model weights, estimated FP16 context and 768 MiB of overhead. The RAM bar shows the file size as a conservative loading estimate. The supervisor checks available memory again at launch.".into()
        } else {
            "The single RAM bank includes model weights, estimated FP16 context and 768 MiB of worker overhead. The Linux supervisor also checks free NVIDIA memory.".into()
        };
        col()
            .gap_6()
            .child(p.title(
                "Reading the memory map",
                format!(
                    "Estimated memory for {} at a {}K context window.",
                    model_name(m),
                    self.ctx / 1024
                ),
            ))
            .child(key)
            .child(
                col()
                    .gap_2()
                    .child(bold("How the estimate works", 16., p.fg))
                    .child(txt(detail, 14., p.sub).max_w(px(620.))),
            )
            .child(row().child(p.link_button(
                "back-to-fit",
                "arrow-left",
                "Back to setup",
                cx,
                move |s, w, cx| s.go(Page::Setup(i), w, cx),
            )))
    }
}

pub(super) fn thousands(n: u32) -> String {
    if n < 1000 {
        n.to_string()
    } else {
        format!("{},{:03}", n / 1000, n % 1000)
    }
}
