use super::*;
impl Studio {
    pub(super) fn update_preferences(&self, p: Ink, cx: &Context<Self>) -> Div {
        let (status, label) = match self.updates.phase {
            Phase::Checking => ("Checking for updates…", "View"),
            Phase::Current => ("Up to date", "Check again"),
            Phase::Available => ("Update available", "View update"),
            Phase::Downloading(_) => ("Downloading update", "View progress"),
            Phase::Ready(_) => ("Update ready", "View update"),
            Phase::Installing => ("Verifying update…", "View"),
            Phase::Installed => ("Restart to finish updating", "View"),
            Phase::Failed(_) => ("Update check or download failed", "Retry"),
            Phase::Idle if self.book.updates.reminder > update::now() => {
                ("Reminder set for tomorrow", "Check now")
            }
            _ => ("Stable release", "Check now"),
        };
        p.card()
            .child(
                row()
                    .p_4()
                    .child(logo(5.))
                    .child(p.pair(format!("Mosaic Studio {}", update::VERSION), status))
                    .child(p.btn(
                        "update-check",
                        "rotate-ccw",
                        label,
                        false,
                        cx,
                        |s, _, cx| s.open_updates(cx),
                    )),
            )
            .child(p.divider())
            .child(
                row()
                    .p_4()
                    .child(p.pair(
                        "Check automatically",
                        "Check GitHub daily. Ask before downloading.",
                    ))
                    .child(p.btn(
                        "auto-check",
                        "",
                        if self.book.updates.disabled {
                            "Off"
                        } else {
                            "On"
                        },
                        false,
                        cx,
                        |s, _, _| {
                            s.book.updates.disabled = !s.book.updates.disabled;
                            s.save();
                        },
                    )),
            )
    }

    pub(super) fn update_panel(&self, p: Ink, cx: &Context<Self>) -> Div {
        let release = self.updates.release.as_ref();
        let portable = matches!(&self.updates.phase,Phase::Ready(path) if path.extension().is_some_and(|v|v=="AppImage"));
        let replace = portable && update::running_image().is_some();
        let (title,detail) = match &self.updates.phase {
            Phase::Available=>{
                let r=release.unwrap();
                ("Update available",format!("Mosaic Studio {} is ready. You’re on v{}. Download the {:.0} MB update?",r.tag,update::VERSION,r.size as f64/1e6))
            }
            Phase::Downloading(pct)=>("Downloading update",format!("{}% of {:.0} MB",pct,release.unwrap().size as f64/1e6)),
            Phase::Ready(_) if replace=>("Update ready","Replace this AppImage with the verified update? You can keep working until you restart Studio.".into()),
            Phase::Ready(_) if portable=>("AppImage ready","Quit Studio before opening the verified AppImage. This portable copy keeps your current installation intact.".into()),
            Phase::Ready(_) if cfg!(target_os="macos")=>("Update ready","Open the verified disk image and drag Mosaic Studio to Applications.".into()),
            Phase::Ready(_)=>("Update ready","Open the verified installer to finish updating Studio.".into()),
            Phase::Installing=>("Verifying update","Checking the installer against the release checksum…".into()),
            Phase::Installed=>("Update installed","Quit and reopen Mosaic Studio to use the new version.".into()),
            Phase::Checking=>("Checking for updates","Looking for the latest stable version on GitHub…".into()),
            Phase::Failed(message)=>("Update unavailable",message.clone()),
            _=>("You’re up to date",format!("You’re running Mosaic Studio {}.",update::VERSION)),
        };
        let mut card = col()
            .w(px(388.))
            .p(px(18.))
            .gap_3()
            .rounded(px(16.))
            .bg(p.card)
            .border_1()
            .border_color(p.edge)
            .shadow_lg()
            .occlude()
            .child(
                row()
                    .child(
                        row()
                            .size(px(34.))
                            .justify_center()
                            .rounded(px(10.))
                            .bg(p.pick)
                            .child(ico(
                                match self.updates.phase {
                                    Phase::Current | Phase::Ready(_) => "circle-check",
                                    Phase::Failed(_) => "circle-alert",
                                    _ => "download",
                                },
                                18.,
                                p.link,
                            )),
                    )
                    .child(bold(title, 16., p.fg))
                    .child(spacer())
                    .child(p.icon("close-update", "x", cx, |s, _, _| s.updates.visible = false)),
            )
            .child(txt(detail, 14., p.sub));
        if let Phase::Downloading(pct) = self.updates.phase {
            card = card.child(
                div().h(px(5.)).rounded_full().bg(p.hover).child(
                    div()
                        .h_full()
                        .rounded_full()
                        .bg(p.link)
                        .w(relative(pct as f32 / 100.)),
                ),
            );
        }
        if let Some(r) = release {
            let url = format!("{}/tag/{}", update::RELEASES, r.tag);
            card = card.child(row().child(p.link_button(
                "whats-new",
                "arrow-up-right",
                "Release notes",
                cx,
                move |_, _, cx| cx.open_url(&url),
            )));
        }
        let mut actions = row().justify_end();
        match &self.updates.phase {
            Phase::Available => {
                actions = actions
                    .child(p.btn(
                        "update-later",
                        "",
                        "Remind me later",
                        false,
                        cx,
                        |s, _, _| s.remind_later(),
                    ))
                    .child(p.btn(
                        "download-update",
                        "download",
                        "Update now",
                        true,
                        cx,
                        |s, _, cx| s.download_update(cx),
                    ))
            }
            Phase::Ready(path) => {
                let show = path.clone();
                actions = actions.child(p.btn(
                    "reveal",
                    "folder",
                    if portable && !replace {
                        "Show AppImage"
                    } else {
                        "Show file"
                    },
                    portable && !replace,
                    cx,
                    move |_, _, cx| cx.reveal_path(&show),
                ));
                if !portable || replace {
                    actions = actions.child(p.btn(
                        "install",
                        "download",
                        if replace {
                            "Install update"
                        } else {
                            "Open installer"
                        },
                        true,
                        cx,
                        |s, _, cx| s.install_update(cx),
                    ));
                }
            }
            Phase::Installed => {
                actions = actions.child(p.btn("quit-later", "", "Later", false, cx, |s, _, _| {
                    s.updates.visible = false
                }));
                if !self.busy() {
                    actions = actions.child(p.btn(
                        "quit-installed",
                        "",
                        "Quit Studio",
                        true,
                        cx,
                        |s, _, cx| {
                            if !s.busy() {
                                s.snapshot(cx);
                                s.save();
                                cx.quit()
                            }
                        },
                    ));
                }
            }
            Phase::Failed(_) => {
                actions = actions.child(p.btn(
                    "retry-update",
                    "rotate-ccw",
                    "Try again",
                    false,
                    cx,
                    |s, _, cx| s.check_update(true, cx),
                ))
            }
            _ => (),
        }
        if !matches!(
            self.updates.phase,
            Phase::Checking | Phase::Current | Phase::Downloading(_) | Phase::Installing
        ) {
            card = card.child(actions.mt_1());
        }
        let popup = if self.book.no_motion {
            card.into_any_element()
        } else {
            card.with_animation(
                ("update-in", self.updates.transition as usize),
                Animation::new(Duration::from_millis(210)),
                |d, t| {
                    let f = (1. - t).powi(3);
                    d.relative().top(px(-9. * f)).opacity(1. - f)
                },
            )
            .into_any_element()
        };
        col().absolute().top(px(62.)).right(px(14.)).child(popup)
    }
}
