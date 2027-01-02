use super::*;

impl Studio {
    pub(super) fn schedule_updates(&mut self, cx: &mut Context<Self>) {
        // Keep update I/O off the inference queue. A long-running instance
        // should also honor the reminder without requiring a restart.
        cx.spawn(async move |weak, cx| {
            gpui::Timer::after(Duration::from_secs(3)).await;
            loop {
                if weak
                    .update(cx, |s, cx| {
                        if !s.busy()
                            && !s.updates.busy()
                            && !s.updates.visible
                            && s.book.updates.due(update::now())
                        {
                            s.check_update(false, cx);
                        }
                    })
                    .is_err()
                {
                    break;
                }
                gpui::Timer::after(Duration::from_secs(60)).await;
            }
        })
        .detach();
    }
    pub(super) fn open_updates(&mut self, cx: &mut Context<Self>) {
        if matches!(
            self.updates.phase,
            Phase::Idle | Phase::Current | Phase::Failed(_)
        ) {
            self.check_update(true, cx)
        } else {
            self.updates.show()
        }
    }

    pub(super) fn install_update(&mut self, cx: &mut Context<Self>) {
        if self.busy() {
            self.notice = "Finish your current task before installing.".into();
            self.updates.visible = false;
            return;
        }
        let (Phase::Ready(path), Some(release)) =
            (&self.updates.phase, self.updates.release.clone())
        else {
            return;
        };
        let path = path.clone();
        let target = update::running_image().filter(|_| release.name.ends_with(".AppImage"));
        if target.is_none() && release.name.ends_with(".AppImage") {
            cx.reveal_path(&path);
            return;
        }
        self.updates.phase = Phase::Installing;
        let task = self.rt.spawn_blocking(move || -> Result<_> {
            update::prepare(&path, &release, target.as_deref())?;
            Ok((path, target.is_some()))
        });
        cx.spawn(async move |weak, cx| {
            let result = task.await.context("Install stopped.").and_then(|r| r);
            let _ = weak.update(cx, |s, cx| {
                match result {
                    Ok((_, true)) => s.updates.phase = Phase::Installed,
                    Ok((path, false)) => {
                        s.updates.phase = Phase::Ready(path.clone());
                        if !s.busy() {
                            cx.open_with_system(&path);
                            s.updates.visible = false;
                        }
                    }
                    Err(err) => {
                        s.updates.phase =
                            Phase::Failed(format!("Could not install the update. {err}"))
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }

    pub(super) fn check_update(&mut self, manual: bool, cx: &mut Context<Self>) {
        if manual {
            self.updates.show();
        }
        if self.updates.busy() {
            return;
        }
        self.updates.phase = Phase::Checking;
        self.updates.release = None;
        let task = self.rt.spawn(update::check());
        cx.spawn(async move |weak, cx| {
            let result = task.await.context("Update check stopped.").and_then(|r| r);
            let _ = weak.update(cx, |s, cx| {
                let now = update::now();
                s.book.updates.reminder = 0;
                s.book.updates.checked = now;
                match result {
                    Ok(Some(release)) => {
                        s.updates.release = Some(release);
                        s.updates.phase = Phase::Available;
                        if !manual && !s.book.updates.disabled && !s.busy() {
                            s.updates.show();
                        }
                    }
                    Ok(None) => s.updates.phase = Phase::Current,
                    Err(_) => {
                        // No startup error dialog when working offline.
                        s.book.updates.checked = now.saturating_sub(update::DAY - 3600);
                        s.updates.phase = Phase::Failed(
                            "Couldn’t check GitHub. Check your connection and try again.".into(),
                        );
                    }
                }
                s.save();
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn remind_later(&mut self) {
        self.book.updates.reminder = update::now() + update::DAY;
        self.updates.visible = false;
        self.updates.phase = Phase::Idle;
        self.updates.release = None;
        self.save();
    }

    pub(super) fn download_update(&mut self, cx: &mut Context<Self>) {
        if self.updates.busy() {
            return;
        }
        let Some(release) = self.updates.release.clone() else {
            return;
        };
        let (tx, rx) = async_channel::bounded(101);
        let task = self
            .rt
            .spawn(update::download(self.home.clone(), release, tx));
        self.updates.phase = Phase::Downloading(0);
        cx.spawn(async move |weak, cx| {
            while let Ok(pct) = rx.recv().await {
                if weak
                    .update(cx, |s, cx| {
                        s.updates.phase = Phase::Downloading(pct);
                        cx.notify()
                    })
                    .is_err()
                {
                    task.abort();
                    return;
                }
            }
            let result = task.await.context("Download stopped.").and_then(|r| r);
            let _ = weak.update(cx, |s, cx| {
                s.updates.phase = match result {
                    Ok(path) => Phase::Ready(path),
                    Err(e) => Phase::Failed(format!("Download failed. {e}")),
                };
                if !s.busy() {
                    s.updates.show();
                }
                cx.notify();
            });
        })
        .detach();
    }
}
