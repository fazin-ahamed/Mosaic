use super::*;
mod chat;
mod map;
mod setup;
mod updates;

fn model_name(m: &Model) -> String {
    if m.unified {
        "Qwen4 35B A3B".into()
    } else {
        m.name.clone()
    }
}
fn disk_size(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}
fn file_count(m: &Model) -> String {
    format!(
        "{} GGUF file{}",
        m.files,
        if m.files == 1 { "" } else { "s" }
    )
}
fn heading(text: impl Into<SharedString>, p: Ink) -> Div {
    bold(text, 26., p.fg)
        .font_family("Inter Display")
        .line_height(px(31.2))
}

use crate::engine::median;
use crate::model::{GIB, size as bytes};
use gpui_component::input::Input;

#[derive(Clone, Copy)]
struct Ink {
    light: bool,
    base: Hsla,
    side: Hsla,
    card: Hsla,
    hover: Hsla,
    line: Hsla,
    edge: Hsla,
    fg: Hsla,
    sub: Hsla,
    muted: Hsla,
    pick: Hsla,
    blue: Hsla,
    link: Hsla,
    ok: Hsla,
    warn: Hsla,
}
fn color(c: u32) -> Hsla {
    rgb(c).into()
}
fn row() -> Div {
    div().flex().items_center().gap_2().min_w_0()
}
fn col() -> Div {
    div().flex().flex_col().min_w_0()
}
fn spacer() -> Div {
    div().flex_1()
}
fn txt(s: impl Into<SharedString>, n: f32, c: Hsla) -> Div {
    div()
        .text_size(px(n))
        .line_height(px(n * 1.47))
        .text_color(c)
        .child(s.into())
}
fn bold(s: impl Into<SharedString>, n: f32, c: Hsla) -> Div {
    txt(s, n, c).font_weight(FontWeight::SEMIBOLD)
}
fn ico(name: &'static str, n: f32, c: Hsla) -> Svg {
    svg().path(name).size(px(n)).flex_none().text_color(c)
}
fn gradient(a: u32, b: u32) -> Background {
    linear_gradient(
        145.,
        linear_color_stop(color(a), 0.),
        linear_color_stop(color(b), 1.),
    )
    .into()
}
fn logo(unit: f32) -> Div {
    let mut d = div()
        .relative()
        .flex_none()
        .w(px(unit * 5.))
        .h(px(unit * 4.));
    for (x, y, k) in [
        (0, 0, 2),
        (4, 0, 2),
        (0, 1, 1),
        (1, 1, 1),
        (3, 1, 1),
        (4, 1, 1),
        (0, 2, 1),
        (2, 2, 2),
        (4, 2, 1),
        (0, 3, 0),
        (4, 3, 0),
    ] {
        d = d.child(
            div()
                .absolute()
                .left(px(x as f32 * unit))
                .top(px(y as f32 * unit))
                .size(px(unit * 0.86))
                .rounded(px(unit * 0.2))
                .bg(rgb([0x2f66f3, 0x589bff, 0x88d9ff][k])),
        );
    }
    d
}
fn tile(name: &'static str, n: f32) -> Div {
    let bg = if name == "qwen" {
        gradient(0x7d79ff, 0x5a4fe0)
    } else {
        gradient(0x4f8dff, 0x2a5fe6)
    };
    row()
        .size(px(n))
        .rounded(px(n * 0.26))
        .flex_none()
        .justify_center()
        .bg(bg)
        .child(ico(name, n * 0.58, white()))
}
fn glyph(m: &Model) -> &'static str {
    if m.arch.starts_with("qwen") {
        "qwen"
    } else {
        "boxes"
    }
}
fn dot(c: Hsla) -> Div {
    div().size(px(7.)).flex_none().rounded_full().bg(c)
}
fn click(
    id: impl Into<SharedString>,
    bg: Hsla,
    cx: &Context<Studio>,
    f: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
) -> Stateful<Div> {
    row()
        .id(id.into())
        .cursor_pointer()
        .rounded(px(8.))
        .hover(move |x| x.bg(bg))
        .active(|d| d.opacity(0.72))
        .on_click(cx.listener(move |s, _, w, cx| {
            cx.stop_propagation();
            f(s, w, cx);
            cx.notify()
        }))
}
fn toggle<T: std::hash::Hash + Eq>(set: &mut HashSet<T>, key: T) {
    if !set.remove(&key) {
        set.insert(key);
    }
}
impl Ink {
    fn new(light: bool) -> Self {
        let [
            base,
            side,
            card,
            hover,
            line,
            edge,
            fg,
            sub,
            muted,
            pick,
            blue,
            link,
            ok,
            warn,
        ] = if light {
            [
                0xffffff, 0xf4f5f8, 0xffffff, 0xeceef3, 0xe4e7ed, 0xd0d5df, 0x12161f, 0x4c5566,
                0x646d7f, 0xe4ecff, 0x2459e6, 0x1f50cc, 0x08735b, 0x8f4c04,
            ]
        } else {
            [
                0x121317, 0x0c0d10, 0x181a1f, 0x22252c, 0x25282f, 0x343942, 0xf3f5f9, 0xaab1be,
                0x8b93a2, 0x1a2747, 0x2f66f3, 0x92b5ff, 0x5fd3b3, 0xffbd6b,
            ]
        }
        .map(color);
        Self {
            light,
            base,
            side,
            card,
            hover,
            line,
            edge,
            fg,
            sub,
            muted,
            pick,
            blue,
            link,
            ok,
            warn,
        }
    }
    fn mark(self) -> Hsla {
        color(if self.light { 0x2d63ea } else { 0x6c9aff })
    }
    fn badge(self, label: &'static str, icon: &'static str, c: Hsla) -> Div {
        row()
            .flex_none()
            .gap(px(5.))
            .rounded(px(7.))
            .px_2()
            .h(px(26.))
            .bg(c.opacity(0.10))
            .child(ico(icon, 14., c))
            .child(txt(label, 12., c).font_weight(FontWeight::MEDIUM))
    }
    fn link_button(
        self,
        id: &'static str,
        icon: &'static str,
        label: &'static str,
        cx: &Context<Studio>,
        f: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
    ) -> Stateful<Div> {
        click(id, self.hover, cx, f)
            .h(px(32.))
            .gap(px(6.))
            .child(ico(icon, 15., self.link))
            .child(txt(label, 13., self.link).font_weight(FontWeight::MEDIUM))
    }
    fn btn(
        &self,
        id: impl Into<SharedString>,
        icon: &'static str,
        label: impl Into<SharedString>,
        primary: bool,
        cx: &Context<Studio>,
        f: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
    ) -> Stateful<Div> {
        let label = label.into();
        let c = if primary { white() } else { self.fg };
        click(
            id,
            if primary { color(0x4176fb) } else { self.hover },
            cx,
            f,
        )
        .flex_none()
        .justify_center()
        .h(px(if primary { 42. } else { 36. }))
        .px(px(if primary { 18. } else { 14. }))
        .when(primary, |d| {
            d.bg(self.blue)
                .shadow_sm()
                .border_1()
                .border_color(white().opacity(0.14))
        })
        .when(!primary, |d| {
            d.bg(self.card).border_1().border_color(self.line)
        })
        .when(!icon.is_empty() && icon != "arrow-right", |d| {
            d.child(ico(icon, 16., if primary { c } else { self.sub }))
        })
        .when(!label.is_empty(), |d| {
            d.child(
                txt(label, if primary { 14. } else { 13. }, c).font_weight(if primary {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                }),
            )
        })
        .when(icon == "arrow-right", |d| d.child(ico(icon, 17., c)))
    }
    fn icon(
        self,
        id: &'static str,
        icon: &'static str,
        cx: &Context<Studio>,
        f: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
    ) -> Stateful<Div> {
        click(id, self.hover, cx, f)
            .size(px(34.))
            .flex_none()
            .justify_center()
            .child(ico(icon, 18., self.sub))
    }
    fn card(self) -> Div {
        col()
            .flex_none()
            .bg(self.card)
            .rounded(px(14.))
            .border_1()
            .border_color(self.line)
            .overflow_hidden()
    }
    fn pair(self, a: impl Into<SharedString>, b: impl Into<SharedString>) -> Div {
        col()
            .flex_auto()
            .gap(px(2.))
            .child(bold(a, 14., self.fg))
            .child(txt(b, 12.5, self.muted))
    }
    fn title(self, a: impl Into<SharedString>, b: impl Into<SharedString>) -> Div {
        col()
            .flex_auto()
            .gap_1()
            .child(heading(a, self))
            .child(txt(b, 13., self.sub))
    }
    fn section(self, a: impl Into<SharedString>) -> Div {
        bold(a, 14., self.fg).mt_2()
    }
    fn item(
        self,
        id: impl Into<SharedString>,
        icon: &'static str,
        name: impl Into<SharedString>,
        sub: impl Into<SharedString>,
        cx: &Context<Studio>,
        f: impl Fn(&mut Studio, &mut Window, &mut Context<Studio>) + 'static,
    ) -> Stateful<Div> {
        click(id, self.hover, cx, f)
            .px_4()
            .py_3()
            .min_h(px(66.))
            .gap(px(14.))
            .rounded_none()
            .child(
                row()
                    .size(px(36.))
                    .flex_none()
                    .rounded(px(10.))
                    .bg(self.hover)
                    .justify_center()
                    .child(ico(icon, 19., self.sub)),
            )
            .child(self.pair(name, sub))
            .child(ico("chevron-right", 16., self.muted))
    }
    fn divider(self) -> Div {
        div().flex_none().h(px(1.)).bg(self.line)
    }
}

impl Studio {
    fn sidebar(&self, p: Ink, slim: bool, cx: &Context<Self>) -> Div {
        let mut nav = col()
            .w(px(if slim { 62. } else { 232. }))
            .h_full()
            .flex_none()
            .px_3()
            .pt_2()
            .pb(px(10.))
            .gap(px(2.));
        let thread = match self.page {
            Page::Chat(i) | Page::Tools(i) => Some(i),
            _ => None,
        };
        for (name, icon, page, selected) in [
            ("Chat", "message-circle", None, thread.is_some()),
            (
                "My models",
                "boxes",
                Some(Page::Library),
                matches!(
                    self.page,
                    Page::Library | Page::Setup(_) | Page::Files(_) | Page::Memory(_)
                ),
            ),
            (
                "Add model",
                "folder-plus",
                Some(Page::Add),
                self.page == Page::Add,
            ),
            (
                "Compare",
                "chart-no-axes-column",
                Some(Page::Compare),
                self.page == Page::Compare,
            ),
        ] {
            let c = if selected { p.fg } else { p.sub };
            nav = nav.child(
                click(name, p.hover, cx, move |s, w, cx| {
                    if let Some(pg) = page {
                        s.go(pg, w, cx)
                    } else {
                        s.thread(false, w, cx)
                    }
                })
                .flex_none()
                .h(px(36.))
                .rounded(px(9.))
                .gap(px(11.))
                .px(px(10.))
                .when(selected, |d| d.bg(p.hover))
                .child(
                    div()
                        .relative()
                        .size(px(18.))
                        .flex_none()
                        .child(ico(icon, 18., if selected { p.mark() } else { c }))
                        .when(
                            name == "Chat" && self.book.threads.iter().any(Thread::waiting),
                            |d| {
                                d.child(
                                    dot(p.warn)
                                        .absolute()
                                        .top(px(-3.))
                                        .right(px(-3.))
                                        .size(px(11.))
                                        .border_2()
                                        .border_color(if selected { p.hover } else { p.side }),
                                )
                            },
                        ),
                )
                .when(!slim, |d| {
                    d.child(txt(name, 14., c).font_weight(FontWeight::MEDIUM))
                }),
            );
        }
        if !slim {
            nav = nav.child(
                row()
                    .mt(px(14.))
                    .h(px(26.))
                    .px(px(10.))
                    .child(txt(
                        if thread.is_some() {
                            "Threads"
                        } else {
                            "Local models"
                        },
                        12.,
                        p.muted,
                    ))
                    .child(spacer())
                    .when(thread.is_some(), |d| {
                        d.child(p.icon("new", "square-pen", cx, move |s, w, cx| {
                            s.thread(true, w, cx)
                        }))
                    }),
            );
            let mut list = col()
                .id("recent")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .gap(px(2.));
            if thread.is_some() {
                let visible =
                    |t: &Thread| !t.turns.is_empty() || !t.draft.is_empty() || t.project.is_some();
                let mut groups = vec![];
                for t in self.book.threads.iter().rev().filter(|t| visible(t)) {
                    if !groups.contains(&t.project) {
                        groups.push(t.project.clone())
                    }
                }
                if groups.is_empty() {
                    list = list.child(txt("No threads yet.", 12.5, p.muted).px(px(10.)).py_2());
                }
                for folder in groups {
                    if folder.is_some() {
                        list = list.child(
                            row()
                                .px_2()
                                .mt_2()
                                .mb_1()
                                .child(ico("folder", 14., p.muted))
                                .child(
                                    txt(
                                        folder
                                            .as_ref()
                                            .and_then(|p| p.file_name())
                                            .map(|s| s.to_string_lossy().into_owned())
                                            .unwrap_or_else(|| "No folder".into()),
                                        12.,
                                        p.sub,
                                    )
                                    .truncate(),
                                ),
                        )
                    }
                    for (i, t) in self
                        .book
                        .threads
                        .iter()
                        .enumerate()
                        .rev()
                        .filter(|(_, t)| visible(t) && t.project == folder)
                    {
                        let busy = self.job.as_ref().is_some_and(|j| j.thread == Some(i));
                        let status = if t.waiting() {
                            p.warn
                        } else if busy {
                            p.link
                        } else if t.turns.last().is_some_and(|t| t.status == "Done") {
                            p.ok
                        } else {
                            p.muted
                        };
                        list = list.child(
                            click(format!("thread{i}"), p.hover, cx, move |s, w, cx| {
                                s.go(Page::Chat(i), w, cx)
                            })
                            .px_2()
                            .h(px(34.))
                            .flex_none()
                            .when(thread == Some(i), |d| d.bg(p.hover))
                            .child(dot(status))
                            .child(txt(t.title(), 13., p.fg).flex_1().truncate())
                            .when(t.waiting(), |d| d.child(txt("Needs you", 11.5, p.warn))),
                        )
                    }
                }
            } else {
                for (i, m) in self.book.models.iter().enumerate().rev() {
                    list = list.child(
                        click(format!("side{i}"), p.hover, cx, move |s, w, cx| {
                            s.go(Page::Setup(i), w, cx)
                        })
                        .h(px(40.))
                        .flex_none()
                        .px(px(6.))
                        .gap(px(10.))
                        .child(tile(glyph(m), 26.))
                        .child(
                            txt(model_name(m), 14., p.sub)
                                .font_weight(FontWeight::MEDIUM)
                                .truncate(),
                        ),
                    )
                }
                if self.book.models.is_empty() {
                    list = list.child(
                        txt("Imported models appear here.", 12., p.muted)
                            .px_2()
                            .pt_1(),
                    )
                }
            }
            nav = nav.child(list)
        } else {
            nav = nav.child(spacer())
        }
        for (label, icon, page) in [
            ("Devices", "cpu", Page::Device),
            ("Preferences", "settings", Page::Settings),
        ] {
            let selected = self.page == page;
            nav = nav.child(
                click(label, p.hover, cx, move |s, w, cx| s.go(page, w, cx))
                    .h(px(36.))
                    .flex_none()
                    .px(px(10.))
                    .gap(px(11.))
                    .when(selected, |d| d.bg(p.hover))
                    .child(ico(icon, 18., if selected { p.mark() } else { p.sub }))
                    .when(!slim, |d| {
                        d.child(
                            txt(label, 14., if selected { p.fg } else { p.sub })
                                .font_weight(FontWeight::MEDIUM),
                        )
                    }),
            );
        }
        nav
    }
    fn head(&self, p: Ink, slim: bool, width: f32, cx: &Context<Self>) -> Div {
        let (icon, title) = match self.page {
            Page::Add => ("folder-plus", "Add model".into()),
            Page::Library => ("boxes", "My models".into()),
            Page::Setup(_) => ("boxes", "Set up model".into()),
            Page::Memory(_) => ("boxes", "Memory map".into()),
            Page::Files(_) => ("boxes", "Local files".into()),
            Page::Chat(i) => {
                let thread = &self.book.threads[i];
                (
                    "message-circle",
                    if thread.turns.is_empty() {
                        self.engine
                            .as_ref()
                            .map_or_else(|| "Chat".into(), |e| e.name.clone())
                    } else {
                        thread.title()
                    },
                )
            }
            Page::Compare => ("chart-no-axes-column", "Compare".into()),
            Page::Settings => ("settings", "Preferences".into()),
            Page::Tools(_) => ("bot", "Tools and permissions".into()),
            Page::Device => ("cpu", "Devices".into()),
        };
        let parent = match self.page {
            Page::Setup(_) | Page::Files(_) | Page::Memory(_) => Some(("My models", Page::Library)),
            Page::Tools(i) => Some(("Chat", Page::Chat(i))),
            _ => None,
        };
        let mut trail = row()
            .flex_1()
            .overflow_hidden()
            .pl_2()
            .gap_2()
            .child(ico(icon, 16., p.link));
        if let Some((label, dest)) = parent
            && width > 860.
        {
            trail = trail
                .child(
                    click("crumb", p.hover, cx, move |s, w, cx| s.go(dest, w, cx))
                        .h(px(28.))
                        .px_1()
                        .child(txt(label, 13., p.sub).font_weight(FontWeight::MEDIUM)),
                )
                .child(ico("chevron-right", 14., p.muted));
        }
        if let Page::Chat(i) = self.page
            && !self.book.threads[i].turns.is_empty()
            && width > 860.
        {
            trail = trail
                .child(txt("Chat", 13., p.sub).font_weight(FontWeight::MEDIUM))
                .child(ico("chevron-right", 14., p.muted));
        }
        trail = trail.child(
            txt(title, 13., p.fg)
                .min_w_0()
                .font_weight(FontWeight::SEMIBOLD)
                .truncate(),
        );
        let gpu = self.device.vram > 0;
        let name = if gpu {
            self.device.gpu.clone()
        } else {
            if cfg!(target_os = "macos") {
                "Unified memory".into()
            } else {
                "System RAM".into()
            }
        };
        let estimate = match self.page {
            Page::Setup(i) | Page::Files(i) | Page::Memory(i) => {
                let plan = self.plan(i);
                if gpu { plan.gpu } else { Some(plan.ram) }
            }
            _ => None,
        };
        let (used, total) = if let Some(bank) = estimate {
            (bank.need(), bank.budget)
        } else if gpu {
            (
                self.device.vram.saturating_sub(self.device.gpu_free),
                self.device.vram,
            )
        } else {
            (
                self.device.total.saturating_sub(self.device.free),
                self.device.total,
            )
        };
        let fraction = (used as f32 / total.max(1) as f32).min(1.);
        let mut device = click("device", p.hover, cx, |s, w, cx| s.go(Page::Device, w, cx))
            .flex_none()
            .h(px(34.))
            .px(px(10.))
            .gap(px(8.))
            .rounded(px(10.))
            .bg(p.card)
            .border_1()
            .border_color(p.line)
            .child(ico(
                if gpu { "nvidia" } else { "cpu" },
                17.,
                if gpu {
                    color(if p.light { 0x548405 } else { 0x9acb4c })
                } else {
                    p.link
                },
            ))
            .when(width > 730., |d| {
                d.child(bold(name, 12.5, p.fg).max_w(px(140.)).truncate())
            });
        if width > 875. && total > 0 {
            let mut meter = row()
                .gap(px(2.))
                .pl(px(9.))
                .border_l_1()
                .border_color(p.edge);
            for n in 0..12 {
                let c = if (n as f32) < fraction * 12. {
                    if used > total {
                        p.warn
                    } else if n < 8 {
                        p.mark()
                    } else {
                        p.link
                    }
                } else {
                    p.edge
                };
                meter = meter.child(div().w(px(3.)).h(px(12.)).rounded(px(1.)).bg(c));
            }
            device = device.child(meter).child(
                row()
                    .gap(px(4.))
                    .child(bold(
                        format!("{:.1}", used as f64 / GIB as f64),
                        12.5,
                        if used > total { p.warn } else { p.fg },
                    ))
                    .child(txt(
                        if width > 1040. {
                            format!("/ {:.1} GiB", total as f64 / GIB as f64)
                        } else {
                            "GiB".into()
                        },
                        12.5,
                        p.sub,
                    )),
            );
        }
        let update_label = match self.updates.phase {
            Phase::Available => Some("Update available".to_owned()),
            Phase::Downloading(n) => Some(format!("{}%", n)),
            Phase::Ready(_) => Some("Update ready".to_owned()),
            Phase::Installing => Some("Verifying…".to_owned()),
            Phase::Installed => Some("Restart to finish".to_owned()),
            _ => None,
        };
        row()
            .flex_1().h_full().pr(px(10.)).gap(px(6.))
            .child(
                row()
                    .w(px(if slim { 92. } else { 232. }))
                    .flex_none()
                    .pl(px(if slim {12.} else {16.}))
                    .pr_2()
                    .gap(px(8.))
                    .child(logo(5.1))
                    .when(!slim, |d|d.child(bold("Mosaic",17.,p.fg).font_family("Inter Display"))
                        .child(click("version",p.hover,cx,|s,_,cx|s.open_updates(cx))
                        .h(px(22.)).px(px(6.)).rounded(px(6.)).border_1().border_color(p.line).bg(p.card)
                        .child(bold(format!("v{}",update::VERSION),11.,p.sub))))
                    .child(spacer())
                    .child(p.icon("fold", "panel-left", cx, move |s, w, _| {
                        if w.viewport_size().width <= px(1000.) {
                            s.rail_override = Some(!s.rail_override.unwrap_or(true));
                        } else {
                            s.book.folded = !slim;
                            s.rail_override = None;
                            s.save()
                        }
                    })),
            )
            .child(
                row()
                    .flex_none().gap_0().rounded(px(10.)).bg(p.card)
                    .border_1().border_color(p.line)
                    .child(
                        p.icon("back", "arrow-left", cx, |s, w, cx| s.history(true, w, cx))
                            .size(px(31.)).opacity(if self.history.is_empty() { 0.35 } else { 1. }),
                    )
                    .child(
                        p.icon("forward", "arrow-right", cx, |s, w, cx| {
                            s.history(false, w, cx)
                        })
                        .size(px(31.)).opacity(if self.forward.is_empty() { 0.35 } else { 1. }),
                    ),
            )
            .child(trail)
            .when_some(update_label, |d, label| d.child(
                click("release",p.hover,cx,|s,_,_|s.updates.show())
                    .flex_none().h(px(34.)).px(px(10.)).bg(p.pick).gap(px(6.))
                    .border_1().border_color(p.link.opacity(0.24))
                    .child(ico("download",16.,p.link))
                    .when(width>800.,|d|d.child(bold(label,12.5,p.link)))))
            .when_some(self.engine.as_ref().filter(|e| !e.stopped()), |d, e| {
                let action = if e.config.is_some() { "Unload" } else { "Disconnect" };
                d.child(p.btn("header-unload", "x", action, false, cx, Studio::unload)
                    .flex_none().h(px(34.)).px(px(10.)))
            })
            .child(device.child(ico("chevron-down", 14., p.muted)))
            .when(matches!(self.page, Page::Chat(i) if slim || !self.book.threads[i].turns.is_empty()), |d| {
                d.child(p.icon("new-thread", "square-pen", cx, |s, w, cx| {
                    if let Page::Chat(_) = s.page {
                        s.thread(true, w, cx)
                    }
                }))
            })
            .child(p.icon(
                "theme",
                if self.book.light { "moon" } else { "sun" },
                cx,
                |s, w, cx| s.change_theme(!s.book.light, w, cx),
            ))
    }

    fn change_theme(&mut self, light: bool, w: &mut Window, cx: &mut Context<Self>) {
        self.book.light = light;
        Theme::change(
            if light {
                ThemeMode::Light
            } else {
                ThemeMode::Dark
            },
            Some(w),
            cx,
        );
        self.save();
    }
    fn add(&self, p: Ink, cx: &Context<Self>) -> Div {
        let mut d = col()
            .gap_3()
            .child(p.title(
                "Add a model",
                "Choose a local model or inspect a public Hugging Face repository.",
            ))
            .child(
                col()
                    .mt_3()
                    .items_center()
                    .gap(px(6.))
                    .rounded(px(18.))
                    .bg(p.card)
                    .border_dashed()
                    .border_1()
                    .border_color(p.edge)
                    .px_6()
                    .pt(px(34.))
                    .pb(px(26.))
                    .child(map::stack())
                    .child(bold("Drop a folder or paste a model link", 16., p.fg).mt_2())
                    .child(
                        txt(
                            "Local GGUF files stay in place. Inspect a link to see download sizes.",
                            13.,
                            p.sub,
                        )
                        .text_center(),
                    )
                    .child(
                        row()
                            .w_full()
                            .max_w(px(520.))
                            .gap(px(10.))
                            .mt_4()
                            .bg(p.side)
                            .border_1()
                            .border_color(p.line)
                            .rounded(px(12.))
                            .pl_3()
                            .pr_1()
                            .py_1()
                            .child(ico("huggingface", 18., p.fg))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.url).appearance(false).cleanable(true)),
                            )
                            .child(p.btn("resolve", "", "Inspect", false, cx, |s, w, cx| {
                                s.resolve(w, cx)
                            })),
                    ),
            );
        if self.remote.is_empty() {
            d = d.child(p.section("Get started")).child(
                p.card()
                    .when_some(self.local_qwen4.clone(), |card, path| {
                        let known = self.book.models.iter().position(|m| m.unified);
                        card.child(p.item(
                            "local-qwen4",
                            "qwen",
                            "Qwen4 35B A3B",
                            "Mosaic Unified  ·  Found both files on this computer",
                            cx,
                            move |s, w, cx| match known {
                                Some(i) => s.go(Page::Setup(i), w, cx),
                                None => s.import(path.clone(), w, cx),
                            },
                        ))
                        .child(p.divider())
                    })
                    .child(p.item(
                        "open",
                        "folder-open",
                        "Existing Mosaic folder",
                        "Find and verify the model files in a folder",
                        cx,
                        |s, w, cx| s.picker(true, None, w, cx),
                    ))
                    .child(p.divider())
                    .child(p.item(
                        "file",
                        "file-box",
                        "Choose a GGUF file",
                        "Select any shard of a split model",
                        cx,
                        |s, w, cx| s.picker(false, None, w, cx),
                    ))
                    .child(p.divider())
                    .child(p.item(
                        "small",
                        "qwen",
                        "Qwen2.5 0.5B Instruct",
                        if self.starter.is_some() {
                            "Use local Q4_K_M  ·  0 B to download"
                        } else {
                            "Explore small GGUF downloads on Hugging Face"
                        },
                        cx,
                        |s, w, cx| {
                            if let Some(file) = s.starter.clone() {
                                s.import(file, w, cx)
                            } else {
                                s.url.update(cx, |a, cx| a.set_value(hub::SMALL, w, cx));
                                s.resolve(w, cx)
                            }
                        },
                    )),
            )
        } else {
            d = d.child(p.section(format!(
                "{}  ·  {}",
                self.remote[0].repo,
                &self.remote[0].revision[..10]
            )));
            d = d.child(txt(
                "Sizes show complete files. Select a download again to resume it.",
                12.5,
                p.sub,
            ));
            for (i, plan) in self.remote.iter().enumerate() {
                d = d.child(
                    p.card().child(
                        row()
                            .p_3()
                            .child(p.pair(
                                plan.files[0].0.clone(),
                                format!(
                                    "{} file{}  ·  SHA-256 provided",
                                    plan.files.len(),
                                    if plan.files.len() > 1 { "s" } else { "" }
                                ),
                            ))
                            .child(p.btn(
                                format!("get{i}"),
                                "hard-drive",
                                if self.book.models.iter().any(|m| plan.matches(m)) {
                                    "Reuse local files".to_string()
                                } else {
                                    format!("Download {}", bytes(plan.bytes()))
                                },
                                true,
                                cx,
                                move |s, w, cx| s.download(i, w, cx),
                            )),
                    ),
                )
            }
        }
        d
    }
    fn library(&self, p: Ink, cx: &Context<Self>) -> Div {
        let mut list = p.card();
        if self.book.models.is_empty() {
            list = list.child(p.item(
                "first",
                "folder-open",
                "Choose your first model",
                "Bring a local file or inspect a Hugging Face link.",
                cx,
                |s, w, cx| s.go(Page::Add, w, cx),
            ));
        }
        for (i, m) in self.book.models.iter().enumerate() {
            let ready = self
                .engine
                .as_ref()
                .filter(|e| !e.stopped())
                .and_then(|e| e.config.as_ref())
                .is_some_and(|c| c.model == *m);
            let status = if ready {
                p.badge("Loaded", "check", p.ok)
            } else if m.unified {
                p.badge("Verified", "shield-check", p.ok)
            } else {
                p.badge("Local", "hard-drive", p.sub)
            };
            if i != 0 {
                list = list.child(p.divider())
            }
            list = list.child(
                click(format!("pick{i}"), p.hover, cx, move |s, w, cx| {
                    s.go(Page::Setup(i), w, cx)
                })
                .min_h(px(66.))
                .rounded_none()
                .px_4()
                .py_3()
                .gap(px(14.))
                .child(tile(glyph(m), 36.))
                .child(p.pair(
                    model_name(m),
                    format!("{} · {} · {}", m.quant, file_count(m), disk_size(m.bytes)),
                ))
                .child(status)
                .child(ico("chevron-right", 16., p.muted)),
            );
        }
        col()
            .gap(px(14.))
            .child(
                row()
                    .mb(px(10.))
                    .child(p.title("My models", "Local files stay in their original folders."))
                    .child(
                        p.btn("add", "folder-plus", "Add model", false, cx, |s, w, cx| {
                            s.go(Page::Add, w, cx)
                        }),
                    ),
            )
            .child(list)
            .child(row().child(p.link_button(
                "import-folder",
                "folder-open",
                "Import a folder",
                cx,
                |s, w, cx| s.picker(true, None, w, cx),
            )))
    }

    // Recorded study, never mixed with the user's own profiles.
    // Sources: run-20261231-studio/audit.json and
    // frontier/refresh/publish/evidence/packet/README.md.
    fn study(&self, p: Ink, cx: &Context<Self>) -> Div {
        let mut table = p.card();
        for (k, (title, rate, hits, shade, status, icon, tone)) in [
            (
                "Serial reference",
                35.24,
                8,
                p.muted,
                "Control",
                "target",
                p.sub,
            ),
            ("Expert cache", 48.80, 8, p.mark(), "Matched", "check", p.ok),
            (
                "Cache + two draft tokens",
                60.14,
                0,
                color(0xd98e3c),
                "Diverged",
                "circle-alert",
                p.warn,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if k != 0 {
                table = table.child(p.divider())
            }
            let mut cells = row().gap(px(4.));
            for n in 0..8 {
                cells = cells.child(div().size(px(17.)).rounded(px(4.)).when_else(
                    n < hits,
                    |d| d.bg(p.mark()),
                    |d| d.border_1().border_color(tone),
                ));
            }
            table = table.child(
                row()
                    .p_5()
                    .gap_6()
                    .child(
                        col().flex_1().gap_2().child(bold(title, 14., p.fg)).child(
                            row()
                                .gap_3()
                                .child(
                                    div().flex_1().child(
                                        div()
                                            .h(px(26.))
                                            .rounded(px(6.))
                                            .bg(shade)
                                            .w(relative(rate / 60.14)),
                                    ),
                                )
                                .child(
                                    row()
                                        .gap_1()
                                        .child(bold(format!("{rate:.2}"), 16., p.fg))
                                        .child(txt("tok/s", 12., p.muted)),
                                ),
                        ),
                    )
                    .child(
                        col()
                            .items_start()
                            .gap_2()
                            .w(px(200.))
                            .flex_none()
                            .child(p.badge(status, icon, tone))
                            .child(cells)
                            .child(txt(format!("{hits} of 8 sequences matched"), 12., p.muted)),
                    ),
            );
        }
        col().gap_6().child(p.title("Qwen4 Unified","Recorded benchmarks · Linux · RTX 3060 12 GB · 8K context"))
            .child(p.card().p_5().gap_2()
                .child(bold("Balanced · 66.84 tok/s average decode",16.,p.fg))
                .child(txt("Studio matched all 2,766 reference token IDs across 22 requests with the 16 × 19 cache. Including prompt processing and local HTTP, it averaged 58.68 tok/s.",14.,p.sub).line_height(px(22.)))
                .child(txt("Peak worker memory · 4.08 GiB RAM · 7.73 GiB VRAM",13.,p.muted)))
            .child(p.card().p_5().gap_2()
                .child(bold("Earlier Speed study · 76.54 tok/s average decode",16.,p.fg))
                .child(txt("A separate test of the previous runtime used a 24 × 83 cache and averaged 66.25 tok/s including prompt processing.",14.,p.sub).line_height(px(22.)))
                .child(txt("Peak worker memory · 5.90 GiB RAM · 7.43 GiB VRAM",13.,p.muted)))
            .child(col().gap_2()
                .child(bold("Earlier cache and drafting study",16.,p.fg))
                .child(txt("Median decode speed for four writing prompts, each repeated twice with a 20 × 48 cache. Each reply was capped at 100 tokens.",14.,p.sub).line_height(px(23.)).max_w(px(620.))))
            .child(table)
            .child(txt("This earlier method changed the third answer at token 3. You can try DFlash2 separately in Unified chat settings.",14.,p.sub))
            .child(row().child(p.link_button("back-setup","arrow-left","Back to setup",cx,|s,w,cx|s.go(s.selected.map_or(Page::Library,Page::Setup),w,cx)))
                .child(spacer()).child(p.link_button("study","arrow-up-right","See study",cx,|_,_,cx|cx.open_url("https://huggingface.co/fazinahamed/Qwen4-35B-A3B-MSC-Unified/blob/6b8039fe4fe39ff5bdcaaf9acc876d0ccf2041b4/evidence/packet/README.md"))))
    }
    fn compare(&self, p: Ink, cx: &Context<Self>) -> Div {
        if self.book.trials.is_empty() {
            return self.study(p, cx);
        }
        let mut d = col().gap_6().child(p.title(
            "Which profile wins?",
            "Local checks · Time to a complete answer on three repeated prompts.",
        ));
        for (i, t) in self.book.trials.iter().enumerate().rev() {
            let a = median(t.reference_ms);
            let b = median(t.candidate_ms);
            let mut card = p.card().p_5().gap_3().child(p.pair(
                t.config.model.name.clone(),
                format!(
                    "{}   ·   {} tokens   ·   {}",
                    t.device, t.config.ctx, t.build
                ),
            ));
            for (title, n, c) in [("Original", a, p.muted), ("Prompt cache", b, p.blue)] {
                card = card.child(
                    row()
                        .child(txt(title, 13., p.sub).w(px(113.)))
                        .child(
                            div().flex_1().rounded_full().h(px(9.)).bg(p.hover).child(
                                div()
                                    .h_full()
                                    .rounded_full()
                                    .w(relative(n as f32 / a.max(b).max(1) as f32))
                                    .bg(c),
                            ),
                        )
                        .child(bold(format!("{n} ms"), 13., p.fg).w(px(72.)).text_right()),
                )
            }
            d = d.child(
                card.child(p.divider()).child(
                    row()
                        .child(txt(
                            format!(
                                "{} of 3 matched   ·   {}",
                                t.matched,
                                if t.cache {
                                    "Cache selected"
                                } else {
                                    "Original selected"
                                }
                            ),
                            13.,
                            if t.matched == 3 { p.ok } else { p.warn },
                        ))
                        .child(spacer())
                        .child(p.btn(
                            format!("export{i}"),
                            "copy",
                            "Copy result",
                            false,
                            cx,
                            move |s, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(
                                    serde_json::to_string_pretty(&s.book.trials[i]).unwrap(),
                                ))
                            },
                        ))
                        .when(t.cache, |d| {
                            d.child(p.btn(
                                format!("revert{i}"),
                                "undo-2",
                                "Revert",
                                false,
                                cx,
                                move |s, _, _| {
                                    s.book.trials[i].cache = false;
                                    s.save()
                                },
                            ))
                        }),
                ),
            )
        }
        d.child(txt("Medians exclude loading. Each run starts with a warm prefix. The check selects caching only when every answer and token sequence matches and the median falls by more than 10%. It does not measure sustained generation speed.",13.,p.sub)).child(p.divider()).child(self.study(p,cx))
    }
    fn preferences(&self, p: Ink, cx: &Context<Self>) -> Div {
        let mut mode = setup::segment_group(p);
        for (light, name, icon) in [(false, "Dark", "moon"), (true, "Light", "sun")] {
            mode = mode.child(
                setup::choice(
                    p,
                    name,
                    name,
                    icon,
                    self.book.light == light,
                    cx,
                    move |s, w, cx| s.change_theme(light, w, cx),
                )
                .w(px(78.)),
            );
        }
        let motion = p.btn(
            "motion",
            "",
            if self.book.no_motion { "On" } else { "Off" },
            false,
            cx,
            |s, _, _| {
                s.book.no_motion = !s.book.no_motion;
                s.save();
            },
        );
        let server = row()
            .child(txt("http://127.0.0.1", 14., p.fg))
            .child(div().w(px(95.)).child(Input::new(&self.port)))
            .child(txt("/v1", 14., p.sub))
            .child(spacer())
            .child(
                p.btn("connect", "plug", "Find models", true, cx, |s, w, cx| {
                    s.connect(w, cx)
                }),
            );
        let warning = "Use a trusted OpenAI-compatible service on this computer. It receives messages and approved tool output. Its own network and memory settings apply.";
        let mut d = col()
            .gap_4()
            .child(p.title("Preferences", "Choose how Mosaic runs on this computer."))
            .child(self.update_preferences(p, cx))
            .child(
                p.card()
                    .child(
                        row()
                            .p_4()
                            .child(p.pair("Theme", "Switch the workspace colors."))
                            .child(mode),
                    )
                    .when(cfg!(windows), |card| {
                        let mut options = setup::segment_group(p);
                        let forced = native::override_backend().ok().flatten();
                        let hint = if let Some(backend) = forced {
                            format!("{} selected by MOSAIC_BACKEND.", backend.label())
                        } else {
                            for choice in [
                                WindowsBackend::Auto,
                                WindowsBackend::Cuda,
                                WindowsBackend::Vulkan,
                            ] {
                                options = options.child(
                                    setup::choice(
                                        p,
                                        format!("backend-{}", choice.label()),
                                        choice.label(),
                                        "",
                                        self.book.windows_backend == choice,
                                        cx,
                                        move |s, _, cx| s.choose_backend(choice, cx),
                                    )
                                    .w(px(72.)),
                                );
                            }
                            match self.device.backend {
                                WindowsBackend::Auto => "Checking GPU support…".into(),
                                WindowsBackend::Cuda if self.device.gpu.is_empty() => {
                                    "CUDA unavailable. Try Vulkan or check your driver.".into()
                                }
                                active if self.book.windows_backend == WindowsBackend::Auto => {
                                    format!("Auto selected {} for this computer.", active.label())
                                }
                                active => format!("Use {} for local models.", active.label()),
                            }
                        };
                        card.child(p.divider()).child(
                            row()
                                .p_4()
                                .child(p.pair("GPU backend", hint))
                                .when(forced.is_none(), |r| r.child(options)),
                        )
                    })
                    .child(p.divider())
                    .child(
                        row()
                            .p_4()
                            .child(p.pair("Device", "Check available memory and worker limits."))
                            .child(p.btn(
                                "current-device",
                                "cpu",
                                if self.device.gpu.is_empty() {
                                    "System RAM".to_string()
                                } else {
                                    self.device.gpu.clone()
                                },
                                false,
                                cx,
                                |s, w, cx| s.go(Page::Device, w, cx),
                            )),
                    )
                    .child(p.divider())
                    .child(
                        row()
                            .p_4()
                            .child(p.pair("Reduce motion", "Skip screen transitions."))
                            .child(motion),
                    ),
            )
            .when(cfg!(target_os = "linux"), |d| {
                d.child(p.section("Storage")).child(p.card().child(p.item(
                    "disk-pacing",
                    "hard-drive",
                    if model::pace_storage() {
                        "Early slowdown on"
                    } else {
                        "Early slowdown off"
                    },
                    "Click to toggle. Emergency temperature protection stays on.",
                    cx,
                    Studio::toggle_cooling,
                )))
            })
            .child(p.section("Connect a local server"))
            .child(
                p.card()
                    .p_4()
                    .gap_3()
                    .child(txt(warning, 13., p.sub))
                    .child(server),
            );
        for (i, e) in self.servers.iter().enumerate() {
            d = d.child(p.card().child(p.item(
                format!("endpoint{i}"),
                "plug",
                e.name.clone(),
                format!("{}  ·  Open chat", e.device),
                cx,
                move |s, w, cx| s.activate(s.servers[i].clone(), w, cx),
            )))
        }
        d.child(p.section("Local data")).child(txt(
            format!(
                "Messages, file edits and tool results are saved as plain text in {}.",
                self.home.display()
            ),
            13.,
            p.sub,
        ))
    }
    fn device_page(&self, p: Ink, cx: &Context<Self>) -> Div {
        let d = &self.device;
        let mut page = col().gap_4().child(
            row()
                .child(p.title(
                    "This computer",
                    "Available memory changes as other apps work.",
                ))
                .child(
                    p.btn("refresh", "rotate-ccw", "Refresh", false, cx, |s, _, cx| {
                        s.refresh(cx)
                    }),
                ),
        );
        for (name, n, free, total) in [
            ("System memory", "memory-stick", d.free, d.total),
            (&d.gpu, "nvidia", d.gpu_free, d.vram),
        ] {
            if total == 0 {
                continue;
            }
            page = page.child(
                p.card()
                    .gap_4()
                    .p_5()
                    .child(
                        row()
                            .child(ico(n, 22., p.link))
                            .child(bold(name.to_string(), 16., p.fg))
                            .child(spacer())
                            .child(txt(
                                format!("{} free of {}", bytes(free), bytes(total)),
                                13.,
                                p.sub,
                            )),
                    )
                    .child(
                        div().w_full().h(px(9.)).rounded_full().bg(p.hover).child(
                            div()
                                .h_full()
                                .rounded_full()
                                .bg(p.blue)
                                .w(relative(1. - free as f32 / total as f32)),
                        ),
                    ),
            )
        }
        let driver = if d.driver.is_empty() {
            "undetected"
        } else {
            &d.driver
        };
        let platform = format!(
            "{}   ·   {}   ·   NVIDIA driver {driver}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        let guard = if self.book.models.iter().any(|m| m.unified) || self.local_qwen4.is_some() {
            "Qwen4 checks available memory before loading. DFlash2 uses a small draft model to propose tokens for Unified to check. An idle model releases memory after 15 minutes or sooner under pressure."
        } else {
            "Standard GGUFs need 12 GiB of available RAM and 7.5 GiB of free NVIDIA memory under the current Linux guard."
        };
        page.child(txt(platform, 13., p.sub))
            .child(txt(guard, 13., p.sub))
            .when_some(self.engine.as_ref(), |d, engine| {
                let (title, hint) = if engine.config.is_some() {
                    (
                        "Unload model",
                        "Free the memory used by this model and keep your chats.",
                    )
                } else {
                    ("Disconnect", "Leave the external server running.")
                };
                d.child(
                    p.card()
                        .child(p.item("unload", "x", title, hint, cx, Studio::unload)),
                )
            })
    }

    fn tools_page(&self, i: usize, p: Ink, cx: &Context<Self>) -> Div {
        let t = &self.book.threads[i];
        let d = col().gap_4().child(p.title(
            "Tools and permissions",
            "Allow runs a tool without asking. Files stay inside the project attached to this chat.",
        ));
        let mut rules = p.card();
        for (k, (icon, name, hint, value)) in [
            (
                "calculator",
                "Calculator",
                "Two numbers and one operation.",
                t.rules.calc,
            ),
            (
                "eye",
                "Read and list",
                "Small text files inside the chosen project.",
                t.rules.read,
            ),
            (
                "file-pen",
                "Write files",
                "Create or replace small text files. Changes can be undone.",
                t.rules.write,
            ),
            (
                "terminal",
                "Run Python tests",
                "Linux only. Read-only project with networking disabled.",
                t.rules.tests,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let mut pick = setup::segment_group(p);
            for policy in [Policy::Off, Policy::Ask, Policy::Allow] {
                if k == 3 && !cfg!(target_os = "linux") && policy != Policy::Off {
                    continue;
                }
                pick = pick.child(
                    setup::choice(
                        p,
                        format!("rule{k}{policy:?}"),
                        format!("{policy:?}"),
                        "",
                        value == policy,
                        cx,
                        move |s, _, _| {
                            if s.busy() {
                                s.notice =
                                    "Finish the current request before changing permissions."
                                        .into();
                                return;
                            }
                            s.book.threads[i].agent = true;
                            let r = &mut s.book.threads[i].rules;
                            *match k {
                                0 => &mut r.calc,
                                1 => &mut r.read,
                                2 => &mut r.write,
                                _ => &mut r.tests,
                            } = policy;
                            s.save()
                        },
                    )
                    .w(px(67.)),
                )
            }
            if k > 0 {
                rules = rules.child(p.divider())
            }
            rules = rules.child(
                row()
                    .gap_4()
                    .px(px(18.))
                    .min_h(px(74.))
                    .child(ico(icon, 18., p.muted))
                    .child(p.pair(name, hint))
                    .child(pick),
            );
        }
        d.child(rules).child(row().child(spacer()).child(p.btn(
            "return",
            "check",
            "Done",
            true,
            cx,
            move |s, w, cx| s.go(Page::Chat(i), w, cx),
        )))
    }
    fn toggle_menu(&mut self, m: Menu) {
        self.menu = if self.menu == m { Menu::None } else { m }
    }
}
// Keep generated text inert. Fenced snippets get a copy action, never a network renderer.
fn reply(text: &str, k: usize, p: Ink, cx: &Context<Studio>) -> Div {
    let mut body = col().flex_none().gap_2();
    for (j, part) in text.split("```").enumerate() {
        let part = part.trim_matches('\n');
        if part.is_empty() {
            continue;
        }
        if j % 2 == 0 {
            body = body.child(txt(part.to_string(), 15., p.fg).line_height(px(24.)));
        } else {
            let (language, source) = part
                .split_once('\n')
                .filter(|(lang, _)| lang.len() < 24 && !lang.contains(' '))
                .unwrap_or(("Code", part));
            let saved = source.to_owned();
            body = body.child(
                p.card()
                    .child(
                        row()
                            .px_3()
                            .py_1()
                            .child(txt(language.to_string(), 12., p.muted))
                            .child(spacer())
                            .child(
                                click(format!("snippet{k}-{j}"), p.hover, cx, move |s, _, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(saved.clone()));
                                    s.notice = "Copied code.".into()
                                })
                                .px_2()
                                .py_1()
                                .child(ico("copy", 14., p.sub))
                                .child(txt("Copy", 12., p.sub)),
                            ),
                    )
                    .child(
                        txt(source.to_string(), 13., p.fg)
                            .font_family("monospace")
                            .p_3()
                            .bg(p.side),
                    ),
            )
        }
    }
    body
}
impl Render for Studio {
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = Ink::new(self.book.light);
        let width = f32::from(w.viewport_size().width);
        let drawer = width < 890. && self.rail_override == Some(false);
        let slim = if width <= 1000. {
            width < 890. || self.rail_override.unwrap_or(true)
        } else {
            self.book.folded
        };
        let available = width - if slim { 62. } else { 232. } - 8.;
        let compact = width <= 1000. || available < 776.;
        let stack = width <= 800. || available < 710.;
        let body = match self.page {
            Page::Library => self.library(p, cx),
            Page::Setup(i) => self.setup(i, p, compact, stack, w, cx),
            Page::Files(i) => self.files_page(i, p, cx),
            Page::Memory(i) => self.map_page(i, p, cx),
            Page::Chat(i) => self.conversation(i, p, cx),
            Page::Tools(i) => self.tools_page(i, p, cx),
            Page::Settings => self.preferences(p, cx),
            Page::Compare => self.compare(p, cx),
            Page::Add => self.add(p, cx),
            Page::Device => self.device_page(p, cx),
        };
        let chat = matches!(self.page, Page::Chat(_));
        let fresh = matches!(self.page,Page::Chat(i) if self.book.threads[i].turns.is_empty());
        let wide = matches!(self.page, Page::Chat(i) if self.book.threads[i].agent && !fresh)
            && available >= 900.
            && w.viewport_size().height >= px(660.);
        let page = col()
            .flex_none()
            .w_full()
            .max_w(px(if chat && !wide { 824. } else { 968. }))
            .px(px(if compact { 24. } else { 32. }))
            .pt(px(if compact { 24. } else { 30. }))
            .pb(px(if compact { 28. } else { 36. }))
            .when(wide, |d| d.pr(px(316.)))
            .when(fresh, |d| d.flex_grow().items_center().justify_center())
            .child(body);
        let (dx, dy) = self.travel;
        let body = if self.book.no_motion || self.transition == 0 {
            page.into_any_element()
        } else {
            page.with_animation(
                ("view", self.transition as usize),
                Animation::new(Duration::from_millis(240)),
                move |d, t| {
                    let f = (1. - t).powi(4);
                    d.opacity(1. - f)
                        .relative()
                        .top(px(f * dy))
                        .left(px(f * dx))
                },
            )
            .into_any_element()
        };
        let mut content = col()
            .flex_1()
            .h_full()
            .min_h_0()
            .rounded(px(14.))
            .overflow_hidden()
            .border_1()
            .border_color(p.line)
            .bg(p.base);
        if self.warm_disk
            && (self.job.is_some() || self.engine.as_ref().is_some_and(|e| !e.stopped()))
        {
            let pacing = model::pace_storage();
            content = content.child(
                row()
                    .flex_none()
                    .gap_2()
                    .px_4()
                    .py_1()
                    .bg(p.warn.opacity(0.10))
                    .child(ico("circle-alert", 16., p.warn))
                    .child(
                        txt(
                            if pacing {
                                "Drive is hot. Mosaic is pacing disk reads."
                            } else {
                                "Drive is hot. Emergency protection is still on."
                            },
                            13.,
                            p.fg,
                        )
                        .flex_1(),
                    )
                    .child(p.link_button(
                        "heat-choice",
                        "sliders-horizontal",
                        if pacing {
                            "Don't slow down again"
                        } else {
                            "Enable slowdown"
                        },
                        cx,
                        Studio::toggle_cooling,
                    )),
            );
        }
        if !self.notice.is_empty() {
            content = content.child(
                row()
                    .flex_none()
                    .bg(p.pick)
                    .px_4()
                    .py_2()
                    .child(ico("info", 16., p.link))
                    .child(
                        col()
                            .id("notice")
                            .flex_1()
                            .max_h(px(96.))
                            .overflow_y_scroll()
                            .child(txt(self.notice.clone(), 13., p.fg).w_full().flex_none()),
                    )
                    .child(p.icon("dismiss", "x", cx, |s, _, _| s.notice.clear())),
            )
        }
        let mut area = col().relative().flex_1().min_h_0().child(
            col()
                .id(("main", self.transition as usize))
                .flex_1()
                .min_h_0()
                .items_center()
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .child(body),
        );
        if let Page::Chat(i) = self.page {
            area = area.child(
                col()
                    .flex_none()
                    .items_center()
                    .child(self.composer(i, p, wide, cx)),
            );
            if wide {
                area = area.child(
                    col()
                        .absolute()
                        .top(px(30.))
                        .right(px(((available - 970.) / 2.).max(0.) + 32.))
                        .w(px(256.))
                        .bottom(px(20.))
                        .id("agent-activity")
                        .overflow_y_scroll()
                        .child(self.run_side(i, p)),
                )
            }
        }
        content = content.child(area);
        match self.page {
            Page::Setup(_) | Page::Add if self.job.as_ref().is_some_and(|j| j.thread.is_none()) => {
                let label = self.job.as_ref().unwrap().label.clone();
                content = content.child(setup::dock(
                    row()
                        .child(ico("clock", 17., p.link))
                        .child(txt(label, 14., p.fg).flex_1().truncate())
                        .child(p.btn("stop-job", "x", "Stop", false, cx, |s, _, _| s.stop())),
                    compact,
                    p,
                ))
            }
            Page::Setup(i) => content = content.child(self.setup_footer(i, p, compact, cx)),
            Page::Files(i) => {
                content = content.child(setup::dock(
                    row()
                        .child(p.link_button(
                            "my-models",
                            "arrow-left",
                            "My models",
                            cx,
                            |s, w, cx| s.go(Page::Library, w, cx),
                        ))
                        .child(spacer())
                        .child(p.btn(
                            "review",
                            "arrow-right",
                            "Review fit",
                            true,
                            cx,
                            move |s, w, cx| s.go(Page::Setup(i), w, cx),
                        )),
                    compact,
                    p,
                ))
            }
            _ => (),
        }
        let mut status = row()
            .flex_none()
            .pl(px(20.))
            .pr(px(12.))
            .h(px(30.))
            .child(if self.engine.as_ref().is_some_and(|e| !e.stopped()) {
                dot(p.ok)
            } else {
                row().child(ico("info", 13., p.muted))
            })
            .child(
                txt(
                    self.engine
                        .as_ref()
                        .map(|e| format!("{}   ·   {}", e.name, e.device))
                        .unwrap_or_else(|| "No model loaded".into()),
                    11.5,
                    p.muted,
                )
                .truncate(),
            )
            .child(spacer());
        if let Some(job) = &self.job {
            if job.thread.is_none() && matches!(self.page, Page::Setup(_) | Page::Add) {
                status = status.child(txt("Setup in progress", 12., p.link));
            } else {
                status = status
                    .child(txt(job.label.clone(), 12., p.link).truncate())
                    .child(
                        click("cancel", p.hover, cx, |s, _, _| s.stop())
                            .px_2()
                            .child(bold("Stop", 12., p.fg)),
                    );
            }
        } else if let Some(i) = self.book.threads.iter().position(Thread::waiting) {
            status = status.child(
                click("review", p.hover, cx, move |s, w, cx| {
                    s.go(Page::Chat(i), w, cx)
                })
                .px_2()
                .child(bold("Review tool request", 12., p.warn)),
            );
        } else {
            status = status.child(
                p.link_button("refresh", "rotate-ccw", "Refresh device", cx, |s, _, cx| {
                    s.refresh(cx)
                })
                .h(px(24.))
                .px(px(6.)),
            )
        }
        col()
            .size_full()
            .bg(p.side)
            .text_color(p.fg)
            .text_size(px(14.))
            .font_family("Inter")
            .on_drop(cx.listener(|s, files: &ExternalPaths, w, cx| {
                if let Some(path) = files.paths().first() {
                    if let Page::Chat(i) = s.page
                        && path.is_dir()
                    {
                        if s.busy() || s.book.threads[i].project.is_some() {
                            s.notice = "Start a new chat to switch project folders.".into();
                        } else {
                            s.book.threads[i].agent = true;
                            s.book.threads[i].project = Some(path.clone());
                            s.save();
                        }
                        cx.notify();
                    } else {
                        s.import(path.clone(), w, cx)
                    }
                }
            }))
            .capture_action(cx.listener(|s, e: &gpui_component::input::Enter, w, cx| {
                if !e.secondary
                    && let Page::Chat(i) = s.page
                    && s.input.focus_handle(cx).is_focused(w)
                {
                    cx.stop_propagation();
                    s.send(i, w, cx);
                    cx.notify()
                }
            }))
            .capture_key_down(cx.listener(|s, e: &KeyDownEvent, w, cx| {
                let k = &e.keystroke;
                if k.key == "escape" {
                    if s.updates.visible {
                        s.updates.visible = false;
                        cx.notify();
                        cx.stop_propagation();
                        return;
                    }
                    s.menu = Menu::None;
                    s.notice.clear();
                    if w.viewport_size().width < px(890.) {
                        s.rail_override = None;
                    }
                    cx.notify()
                }
                if k.modifiers.secondary() && k.key == "n" {
                    s.thread(true, w, cx);
                    cx.stop_propagation()
                }
            }))
            .relative()
            .child(
                gpui_component::TitleBar::new()
                    .h(px(56.))
                    .pl(px(if cfg!(target_os = "macos") { 82. } else { 0. }))
                    .bg(if p.light {
                        gradient(0xf2f6ff, 0xf9fafc)
                    } else {
                        gradient(0x131926, 0x101116)
                    })
                    .border_color(p.line)
                    .child(self.head(
                        p,
                        slim,
                        width - if cfg!(target_os = "macos") { 82. } else { 118. },
                        cx,
                    )),
            )
            .child(
                row()
                    .flex_1()
                    .min_h_0()
                    .items_start()
                    .gap_0()
                    .pr_2()
                    .relative()
                    .child(if drawer {
                        div().w(px(62.)).flex_none()
                    } else {
                        self.sidebar(p, slim, cx)
                    })
                    .child(content)
                    .when(drawer, |d| {
                        d.child(
                            row()
                                .absolute()
                                .top_0()
                                .left_0()
                                .size_full()
                                .gap_0()
                                .occlude()
                                .child(self.sidebar(p, false, cx).bg(p.side).shadow_lg())
                                .child(
                                    click(
                                        "dismiss-sidebar",
                                        black().opacity(0.35),
                                        cx,
                                        |s, _, _| s.rail_override = None,
                                    )
                                    .rounded_none()
                                    .bg(black().opacity(0.35))
                                    .flex_1()
                                    .h_full(),
                                ),
                        )
                    }),
            )
            .child(status)
            .when(self.updates.visible, |d| d.child(self.update_panel(p, cx)))
    }
}
