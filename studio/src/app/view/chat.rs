use super::*;

impl Studio {
    pub(super) fn conversation(&self, i: usize, p: Ink, cx: &Context<Self>) -> Div {
        let t = &self.book.threads[i];
        if t.turns.is_empty() {
            let icon = if t.agent {
                "bot"
            } else if self
                .engine
                .as_ref()
                .is_some_and(|e| e.name.to_ascii_lowercase().contains("qwen"))
            {
                "qwen"
            } else {
                "boxes"
            };
            let hint = match &self.engine {
                Some(e) if e.sleeping() => e.device.clone(),
                Some(e) if t.agent && e.ctx > 0 => format!(
                    "{}K window for tools and files on {}",
                    e.ctx / 1024,
                    e.device
                ),
                Some(e) if e.ctx > 0 => {
                    format!("{}  ·  {}  ·  {}K window", e.name, e.device, e.ctx / 1024)
                }
                Some(e) => format!("{}  ·  {}", e.name, e.device),
                None => "Choose a model below or start with a suggestion.".into(),
            };
            let empty = col()
                .w_full()
                .max_w(px(620.))
                .flex_none()
                .items_center()
                .child(tile(icon, 52.))
                .child(
                    heading(
                        if t.agent {
                            "What needs doing?"
                        } else {
                            "What would you like to ask?"
                        },
                        p,
                    )
                    .mt(px(20.)),
                )
                .child(txt(hint, 14., p.sub).mt(px(6.)).text_center());
            let mut group = p.card().mt(px(26.)).w_full();
            let ideas = if t.agent {
                [
                    (
                        "folder",
                        "Explore a project",
                        "List the project files and explain where to start.",
                    ),
                    (
                        "calculator",
                        "Check a calculation",
                        "Use the calculator to compute 17 * 23.",
                    ),
                    (
                        "file-pen",
                        "Write a short README",
                        "Read the project files and draft a README.md for my review.",
                    ),
                ]
            } else {
                [
                    (
                        "file-text",
                        "Draft a note",
                        "Help me write a short update about ",
                    ),
                    (
                        "cpu",
                        "Explain a concept",
                        "How does a language model reuse its context?",
                    ),
                    (
                        "layers",
                        "Make a plan",
                        "Help me plan a small project. Start by asking me about my goals.",
                    ),
                ]
            };
            for (k, (icon, title, msg)) in ideas.into_iter().enumerate() {
                if k > 0 {
                    group = group.child(p.divider())
                }
                group = group.child(
                    click(format!("idea{k}"), p.hover, cx, move |s, w, cx| {
                        s.input.update(cx, |a, cx| {
                            a.set_value(msg, w, cx);
                            a.focus(w, cx);
                            a.set_cursor_position(
                                gpui_component::input::Position::new(0, msg.chars().count() as u32),
                                w,
                                cx,
                            )
                        });
                        if s.book.threads[i].agent && k != 1 && s.book.threads[i].project.is_none()
                        {
                            s.picker(true, Some(i), w, cx)
                        }
                    })
                    .rounded_none()
                    .h(px(if t.agent { 64. } else { 52. }))
                    .px_4()
                    .gap(px(14.))
                    .child(ico(icon, 17., p.muted))
                    .child(
                        col()
                            .flex_1()
                            .gap(px(2.))
                            .child(txt(title, 14., p.fg).font_weight(FontWeight::MEDIUM))
                            .when(t.agent, |d| {
                                d.child(txt(
                                    [
                                        "Lists files in a folder you choose",
                                        "Uses the calculator and shows the result",
                                        "Drafts a file for you to review",
                                    ][k],
                                    12.,
                                    p.muted,
                                ))
                            }),
                    )
                    .child(ico("chevron-right", 15., p.muted)),
                )
            }
            return empty.child(group);
        }
        let mut d = col().w_full().gap_5();
        if t.turns.len() > self.show_turns {
            d = d.child(p.btn(
                "earlier",
                "",
                "Load earlier messages",
                false,
                cx,
                |s, _, _| s.show_turns += 32,
            ))
        }
        for (k, u) in t
            .turns
            .iter()
            .enumerate()
            .skip(t.turns.len().saturating_sub(self.show_turns))
        {
            d = d.child(
                row().w_full().justify_end().child(
                    txt(u.question.clone(), 14., p.fg)
                        .max_w(px(510.))
                        .rounded(px(18.))
                        .rounded_br(px(4.))
                        .bg(p.hover)
                        .py(px(10.))
                        .px_4(),
                ),
            );
            let mut answer = col().flex_none().w_full().gap_2().pb_2().child(
                row()
                    .child(logo(3.8))
                    .child(bold(u.model.clone(), 13., p.fg).truncate())
                    .child(txt(
                        u.status.clone(),
                        12.,
                        if u.status == "Needs you" {
                            p.warn
                        } else {
                            p.muted
                        },
                    ))
                    .child(spacer())
                    .when(!u.reply.is_empty(), |d| {
                        d.child(
                            click(format!("copy{k}"), p.hover, cx, move |s, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(
                                    s.book.threads[i].turns[k].reply.clone(),
                                ));
                                s.notice = "Copied reply.".into();
                            })
                            .p_2()
                            .child(ico("copy", 15., p.muted)),
                        )
                    }),
            );
            if !u.steps.is_empty() {
                let open = self.expanded.contains(&(i, k))
                    != matches!(u.status.as_str(), "Working" | "Needs you");
                let mut steps = p.card().child(
                    click(format!("steps{k}"), p.hover, cx, move |s, _, _| {
                        toggle(&mut s.expanded, (i, k))
                    })
                    .px_3()
                    .py_2()
                    .child(ico(
                        if open {
                            "chevron-down"
                        } else {
                            "chevron-right"
                        },
                        15.,
                        p.sub,
                    ))
                    .child(txt(
                        format!(
                            "{} tool call{}",
                            u.steps.len(),
                            if u.steps.len() > 1 { "s" } else { "" }
                        ),
                        13.,
                        p.sub,
                    ))
                    .child(spacer())
                    .child(txt(
                        if u.steps.iter().any(|x| x.stale) {
                            "Out of date"
                        } else if u.steps.iter().any(|x| x.applied) {
                            "Files changed"
                        } else {
                            "No edits"
                        },
                        12.,
                        p.muted,
                    )),
                );
                if open {
                    for (j, step) in u.steps.iter().enumerate() {
                        let show = self.details.contains(&(i, k, j));
                        let pending = u.status == "Needs you" && j + 1 == u.steps.len();
                        let icon = match step.call.tool.as_str() {
                            "read" => "file-text",
                            "list" => "folder",
                            "tests" => "terminal",
                            "write" => "file-pen",
                            _ => "calculator",
                        };
                        steps = steps.child(p.divider()).child(
                            click(format!("step{k}-{j}"), p.hover, cx, move |s, _, _| {
                                toggle(&mut s.details, (i, k, j))
                            })
                            .px_4()
                            .py_2()
                            .child(ico(icon, 16., p.muted))
                            .child(
                                txt(
                                    format!("{}   {}", step.call.tool, step.call.input),
                                    13.,
                                    p.fg,
                                )
                                .flex_1()
                                .truncate(),
                            )
                            .when(pending, |d| d.child(txt("Needs you", 12., p.warn)))
                            .child(ico(
                                if show {
                                    "chevron-down"
                                } else {
                                    "chevron-right"
                                },
                                14.,
                                p.sub,
                            )),
                        );
                        if show {
                            steps = steps.child(
                                txt(format!("{}\n{}", step.request(), step.output), 13., p.sub)
                                    .p_3()
                                    .bg(p.side),
                            )
                        }
                    }
                }
                answer = answer.child(steps)
            }
            if !u.reply.is_empty() {
                answer = answer.child(reply(&u.reply, k, p, cx))
            }
            if let Some(stats) = &u.stats
                && stats.completion > 0
                && stats.elapsed_ms > 0
            {
                answer = answer.child(txt(
                    format!(
                        "{} output tokens{}   ·   {} ms to first text   ·   {:.2} s total",
                        stats.completion,
                        stats
                            .decode_tps
                            .map(|r| format!("   ·   {r:.1} tok/s decode"))
                            .unwrap_or_default(),
                        stats.first_ms.unwrap_or(0),
                        stats.elapsed_ms as f64 / 1000.
                    ),
                    12.,
                    p.muted,
                ));
            }
            if u.steps.iter().any(|x| x.applied) {
                answer = answer.child(if self.menu == Menu::ConfirmUndo(k) {
                    row()
                        .child(txt("Undo this and all later file edits?", 13., p.warn))
                        .child(p.btn("undo-now", "", "Undo", false, cx, move |s, _, _| {
                            s.undo(i, k)
                        }))
                        .child(p.btn("keep", "", "Keep", false, cx, |s, _, _| s.menu = Menu::None))
                } else {
                    row().child(p.btn(
                        format!("undo{k}"),
                        "undo-2",
                        "Undo changes",
                        false,
                        cx,
                        move |s, _, _| s.menu = Menu::ConfirmUndo(k),
                    ))
                })
            }
            d = d.child(answer)
        }
        d
    }
    pub(super) fn composer(&self, i: usize, p: Ink, wide: bool, cx: &Context<Self>) -> Div {
        let t = &self.book.threads[i];
        let working = self.job.as_ref().is_some_and(|j| j.thread == Some(i));
        let mut panel = col()
            .w_full()
            .max_w(px(if wide { 968. } else { 824. }))
            .px(px(32.))
            .when(wide, |d| d.pr(px(316.)))
            .gap(px(8.))
            .pb_3();
        let mut foot = row().px(px(6.)).h(px(18.));
        if t.waiting() && self.menu == Menu::None {
            let step = t.last().steps.last().unwrap();
            let question = match step.call.tool.as_str() {
                "write" if step.before.is_none() => "Create this file?",
                "write" => "Replace this file?",
                "list" => "List this folder?",
                "read" => "Read this file?",
                "tests" => "Run these tests?",
                _ => "Allow this action?",
            };
            panel = panel.child(
                p.card()
                    .p_4()
                    .gap_3()
                    .border_color(p.edge)
                    .shadow_lg()
                    .child(
                        row()
                            .child(bold(question, 16., p.fg))
                            .when(step.call.tool == "write", |d| {
                                d.child(txt(step.call.input.clone(), 13., p.sub).truncate())
                            }),
                    )
                    .child(review(step, p))
                    .when_some(t.project.as_ref(), |d, path| {
                        d.child(
                            row()
                                .child(ico("folder", 14., p.muted))
                                .child(txt(path.display().to_string(), 12.5, p.sub).truncate()),
                        )
                    })
                    .child(
                        row()
                            .child(p.btn("deny", "", "Deny", false, cx, move |s, w, cx| {
                                s.decide(i, false, w, cx)
                            }))
                            .child(spacer())
                            .child(
                                p.btn(
                                    "approve",
                                    "check",
                                    "Allow once",
                                    true,
                                    cx,
                                    move |s, w, cx| s.decide(i, true, w, cx),
                                )
                                .h(px(36.)),
                            ),
                    ),
            );
        }
        if t.agent || t.project.is_some() {
            let name = t.project.as_ref().map(|p| {
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            });
            foot = foot
                .when(t.project.is_none(), |d| {
                    d.child(
                        click("project", p.hover, cx, move |s, w, cx| {
                            s.picker(true, Some(i), w, cx)
                        })
                        .px_2()
                        .py_1()
                        .child(ico("folder-open", 15., p.sub))
                        .child(
                            txt(
                                name.clone().unwrap_or_else(|| "Choose project".into()),
                                12.5,
                                p.sub,
                            )
                            .truncate(),
                        ),
                    )
                })
                .when(t.project.is_some(), |d| {
                    d.child(ico("folder", 14., p.muted)).child(
                        txt(name.unwrap_or_else(|| "No folder".into()), 12., p.sub).truncate(),
                    )
                })
                .child(spacer())
                .child(
                    txt(
                        if t.waiting() {
                            "A new message declines this action."
                        } else if working {
                            "New messages will queue."
                        } else {
                            "Files stay in the selected project."
                        },
                        12.,
                        p.muted,
                    )
                    .truncate(),
                );
        } else {
            foot = foot.child(txt(
                if working {
                    "New messages will queue."
                } else {
                    "Enter to send  ·  Shift + Enter for a new line"
                },
                12.,
                p.muted,
            ))
        }
        for (k, (_, text)) in self
            .queue
            .iter()
            .enumerate()
            .filter(|(_, q)| q.0 == i)
            .take(3)
        {
            panel = panel.child(
                row()
                    .px_2()
                    .child(ico("clock", 14., p.muted))
                    .child(txt(text.clone(), 13., p.sub).flex_1().truncate())
                    .child(
                        click(format!("now{k}"), p.hover, cx, move |s, w, cx| {
                            if s.book.threads.iter().any(Thread::waiting) {
                                s.notice = "Review the pending action first.".into();
                                return;
                            }
                            s.cancel();
                            if let Some(item) = s.queue.remove(k) {
                                s.queue.push_front(item);
                                s.next(w, cx)
                            }
                        })
                        .px_2()
                        .py_1()
                        .child(bold("Send now", 12., p.link)),
                    )
                    .child(
                        click(format!("drop{k}"), p.hover, cx, move |s, _, _| {
                            s.queue.remove(k);
                        })
                        .p_1()
                        .child(ico("x", 14., p.sub)),
                    ),
            )
        }
        if self.menu == Menu::ConfirmServer {
            panel=panel.child(p.card().gap_2().p_3()
                .child(txt("Send this conversation and tool results to the selected local service? Its network settings apply.",13.,p.fg))
                .child(row().child(p.btn("keep-private","","Cancel",false,cx,|s,_,_|s.menu=Menu::None))
                    .child(p.btn("confirm-server","","Send history",true,cx,move|s,w,cx|{
                        if let Some(e)=s.engine.as_ref(){s.book.threads[i].identity=e.identity();s.menu=Menu::None;s.send(i,w,cx);}
                    }))))
        }
        if self.menu == Menu::Mode {
            let mut m = p.card().shadow_lg().p_1();
            for (k, (label, detail)) in [
                ("Chat only", "Reply without running tools"),
                ("Ask first", "Review file access and available tests"),
                (
                    "Read only",
                    "Allow reads and calculations, disable edits and tests",
                ),
                (
                    "Full access",
                    "Allow all supported tools in this project without asking",
                ),
                ("Custom rules", "Set each tool individually"),
            ]
            .into_iter()
            .enumerate()
            {
                m = m.child(p.item(
                    format!("mode{k}"),
                    if k == 0 {
                        "message-circle"
                    } else {
                        "shield-check"
                    },
                    label,
                    detail,
                    cx,
                    move |s, w, cx| {
                        s.menu = Menu::None;
                        if s.busy() {
                            s.notice =
                                "Finish the current request before changing permissions.".into();
                            return;
                        }
                        if k == 4 {
                            s.go(Page::Tools(i), w, cx);
                            return;
                        }
                        let t = &mut s.book.threads[i];
                        t.agent = k != 0;
                        t.rules = match k {
                            2 => tools::Rules::read_only(),
                            3 => tools::Rules::full(),
                            _ => tools::Rules::default(),
                        };
                        let choose = k == 3 && t.project.is_none();
                        s.save();
                        if choose {
                            s.picker(true, Some(i), w, cx)
                        }
                    },
                ))
            }
            panel = panel.child(if self.book.no_motion {
                m.into_any_element()
            } else {
                m.with_animation(
                    ("permissions-in", i),
                    Animation::new(Duration::from_millis(165)),
                    |d, t| {
                        let f = (1. - t).powi(3);
                        d.relative().top(px(6. * f)).opacity(1. - f)
                    },
                )
                .into_any_element()
            })
        }
        if self.menu == Menu::Models {
            let mut m = p.card().p_1().shadow_lg().child(p.item(
                "change-model",
                "boxes",
                "My models",
                "Select a model for this conversation",
                cx,
                move |s, w, cx| {
                    s.resume = Some(i);
                    s.go(Page::Library, w, cx)
                },
            ));
            if let Some(idx) = self.book.models.iter().position(|m| m.unified) {
                m = m.child(p.item(
                    "mosaic-model",
                    "qwen",
                    "Qwen4 35B A3B",
                    "Open with Mosaic on this computer",
                    cx,
                    move |s, w, cx| {
                        s.resume = Some(i);
                        s.go(Page::Setup(idx), w, cx);
                        s.start(idx, Load::Mosaic, w, cx)
                    },
                ));
            } else {
                m = m.child(p.item(
                    "go-add",
                    "folder-plus",
                    "Add model",
                    "Choose a model for this computer",
                    cx,
                    move |s, w, cx| {
                        s.resume = Some(i);
                        s.go(Page::Add, w, cx)
                    },
                ));
            }
            panel = panel.child(if self.book.no_motion {
                m.into_any_element()
            } else {
                m.with_animation(
                    ("models-in", i),
                    Animation::new(Duration::from_millis(165)),
                    |d, t| {
                        let f = (1. - t).powi(3);
                        d.relative().top(px(6. * f)).opacity(1. - f)
                    },
                )
                .into_any_element()
            })
        }
        let model = click("choose-model", p.hover, cx, |s, _, _| {
            s.toggle_menu(Menu::Models)
        })
        .px_2()
        .h(px(32.))
        .max_w(px(236.))
        .child(ico("boxes", 15., p.sub))
        .child(
            txt(
                self.engine
                    .as_ref()
                    .map(|e| e.name.clone())
                    .unwrap_or_else(|| "Choose model".into()),
                12.5,
                p.sub,
            )
            .truncate(),
        )
        .child(ico("chevrons-up-down", 13., p.muted));
        let mut bar = row().gap_1();
        let mode = if !t.agent {
            "Chat only"
        } else if t.rules == tools::Rules::full() {
            "Full access"
        } else if t.rules == tools::Rules::read_only() {
            "Read only"
        } else if t.rules == tools::Rules::default() {
            "Ask first"
        } else {
            "Custom"
        };
        bar = bar
            .child(
                click("permission", p.hover, cx, |s, _, _| {
                    s.toggle_menu(Menu::Mode)
                })
                .px_2()
                .h(px(32.))
                .child(ico("shield-check", 15., p.sub))
                .child(txt(mode, 12.5, p.sub))
                .child(ico("chevrons-up-down", 13., p.muted)),
            )
            .child(model);
        if t.agent {
            let enabled = ["read", "list", "write", "tests", "calculate"]
                .into_iter()
                .filter(|tool| t.rules.policy(tool, t.project.is_some()) != Policy::Off)
                .count();
            bar = bar.child(
                click("tools", p.hover, cx, move |s, w, cx| {
                    s.go(Page::Tools(i), w, cx)
                })
                .px_2()
                .h(px(32.))
                .child(ico("wrench", 15., p.muted))
                .child(txt(enabled.to_string(), 12.5, p.sub)),
            );
        }
        bar = bar.child(spacer());
        if let Some(e) = &self.engine
            && e.ctx > 0
            && t.usage > 0
            && e.identity() == t.identity
        {
            bar = bar.child(
                txt(
                    format!("{}%", t.usage.saturating_mul(100) / e.ctx as u64),
                    12.,
                    p.muted,
                )
                .mr_1(),
            )
        }
        if working {
            bar = bar.child(p.btn("stop", "", "Stop", false, cx, |s, _, _| s.stop()))
        }
        let ready = !self.input.read(cx).value().trim().is_empty();
        bar = bar.child(
            click(
                "send",
                if ready { color(0x4176fb) } else { p.hover },
                cx,
                move |s, w, cx| s.send(i, w, cx),
            )
            .size(px(36.))
            .flex_none()
            .rounded(px(12.))
            .justify_center()
            .bg(if ready { p.blue } else { p.hover })
            .child(ico("arrow-up", 17., if ready { white() } else { p.muted })),
        );
        panel
            .child(
                p.card()
                    .rounded(px(18.))
                    .border_color(if ready || t.waiting() {
                        p.mark()
                    } else {
                        p.edge
                    })
                    .gap_1()
                    .p(px(6.))
                    .shadow_lg()
                    .child(
                        Input::new(&self.input)
                            .appearance(false)
                            .bordered(false)
                            .focus_bordered(false),
                    )
                    .child(bar),
            )
            .child(foot)
    }
}

// Keep the checklist tied to actions the agent actually requested.
impl Studio {
    pub(super) fn run_side(&self, i: usize, p: Ink) -> Div {
        let t = &self.book.threads[i];
        let turn = t.last();
        let mut activity = col().p_4().gap_3().child(bold("Activity", 13., p.fg));
        if turn.steps.is_empty() {
            activity = activity.child(txt(turn.status.clone(), 13., p.sub));
        }
        for step in turn.steps.iter().rev().take(4).rev() {
            let (icon, shade) = if step.output.is_empty() {
                ("clock", if t.waiting() { p.warn } else { p.link })
            } else if step.stale
                || step.output.starts_with("Failed")
                || step.output.starts_with("Declined")
            {
                ("circle-alert", p.warn)
            } else {
                ("circle-check", p.ok)
            };
            activity = activity.child(
                row().gap_3().child(ico(icon, 16., shade)).child(
                    txt(
                        format!("{}  {}", step.call.tool, step.call.input),
                        13.,
                        p.sub,
                    )
                    .truncate(),
                ),
            );
        }
        let mut files = col().p_4().gap_3().child(bold("Changed files", 13., p.fg));
        let mut paths = HashSet::new();
        for step in t
            .turns
            .iter()
            .rev()
            .flat_map(|turn| turn.steps.iter().rev())
            .filter(|s| s.applied)
        {
            if paths.insert(&step.call.input) && paths.len() <= 3 {
                files = files.child(
                    row()
                        .child(ico("file-pen", 15., p.muted))
                        .child(txt(step.call.input.clone(), 13., p.sub).truncate()),
                );
            }
        }
        if paths.is_empty() {
            files = files.child(txt("None yet", 13., p.muted));
        } else if paths.len() > 3 {
            files = files.child(txt(format!("{} more", paths.len() - 3), 12., p.muted));
        }
        let ctx = self
            .engine
            .as_ref()
            .filter(|e| e.identity() == t.identity)
            .map_or(0, |e| e.ctx);
        let mut context = col().p_4().gap_3().child(
            row()
                .child(bold("Context", 13., p.fg))
                .child(spacer())
                .child(txt(
                    if ctx > 0 {
                        format!("{} of {}K", t.usage, ctx / 1024)
                    } else if t.usage > 0 {
                        format!("{} tokens", t.usage)
                    } else {
                        "—".into()
                    },
                    12.,
                    p.sub,
                )),
        );
        if ctx > 0 {
            context = context.child(
                div()
                    .w_full()
                    .rounded_full()
                    .h(px(8.))
                    .bg(p.edge)
                    .overflow_hidden()
                    .child(
                        div()
                            .h_full()
                            .w(relative((t.usage as f32 / ctx as f32).min(1.)))
                            .bg(p.mark()),
                    ),
            );
        }
        context = context.child(txt(
            if t.usage > 0 {
                "Last reported token usage"
            } else {
                "Waiting for token usage"
            },
            12.,
            p.muted,
        ));
        p.card()
            .bg(p.base)
            .child(activity)
            .child(p.divider())
            .child(files)
            .child(p.divider())
            .child(context)
    }
}

fn review(step: &Step, p: Ink) -> Div {
    let pane = |label: &'static str, text: String, shade: Hsla| {
        col()
            .flex_1()
            .min_w_0()
            .rounded(px(9.))
            .bg(p.side)
            .p_3()
            .gap_1()
            .when(!label.is_empty(), |d| d.child(bold(label, 12., shade)))
            .child(
                col().id(label).max_h(px(104.)).overflow_y_scroll().child(
                    txt(text, 13., p.fg)
                        .font_family("monospace")
                        .w_full()
                        .flex_none(),
                ),
            )
    };
    if step.call.tool == "write" {
        row()
            .w_full()
            .items_start()
            .when_some(step.before.as_ref(), |d, before| {
                d.child(pane("Current", before.clone(), p.sub))
            })
            .child(pane("Proposed", step.call.text.clone(), p.ok))
    } else {
        row().w_full().child(pane("", step.request(), p.sub))
    }
}
