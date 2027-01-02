use super::*;
use crate::update::Phase;
use std::sync::Weak;

impl Core {
    pub(super) fn schedule_updates(self: &Arc<Self>) {
        // Keep update I/O off the inference queue. A long-running instance
        // should also honor the reminder without requiring a restart.
        let weak: Weak<Self> = Arc::downgrade(self);
        self.rt.spawn(async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            while let Some(core) = weak.upgrade() {
                let due = {
                    let s = core.lock();
                    !s.busy() && !s.updates.busy() && s.book.updates.due(update::now())
                };
                if due {
                    core.check_update(false);
                }
                drop(core);
                tokio::time::sleep(Duration::from_secs(60)).await;
            }
        });
    }
    pub(super) fn check_update(self: &Arc<Self>, manual: bool) {
        let start = self.update(|s, _| {
            if s.updates.busy() {
                return false;
            }
            s.updates.phase = Phase::Checking;
            s.updates.release = None;
            true
        });
        if !start {
            return;
        }
        let core = self.clone();
        self.rt.spawn(async move {
            let result = update::check().await;
            core.update(|s, core| {
                let now = update::now();
                s.book.updates.reminder = 0;
                s.book.updates.checked = now;
                match result {
                    Ok(Some(release)) => {
                        s.updates.release = Some(release);
                        s.updates.phase = Phase::Available;
                    }
                    Ok(None) => s.updates.phase = Phase::Current,
                    Err(_) => {
                        // Stay quiet at startup when working offline.
                        s.book.updates.checked = now.saturating_sub(update::DAY - 3600);
                        s.updates.phase = if manual {
                            Phase::Failed(
                                "Couldn't reach GitHub. Check your connection and try again."
                                    .into(),
                            )
                        } else {
                            Phase::Idle
                        };
                    }
                }
                s.save(core);
            });
        });
    }
    pub(super) fn download_update(self: &Arc<Self>) {
        let started = self.update(|s, _| {
            if s.updates.busy() {
                return None;
            }
            let release = s.updates.release.clone()?;
            s.updates.phase = Phase::Downloading(0);
            Some((s.home.clone(), release))
        });
        let Some((home, release)) = started else {
            return;
        };
        let (tx, rx) = async_channel::bounded(101);
        let task = self.rt.spawn(update::download(home, release, tx));
        let core = self.clone();
        self.rt.spawn(async move {
            while let Ok(pct) = rx.recv().await {
                core.update(|s, _| s.updates.phase = Phase::Downloading(pct));
            }
            let result = task.await.context("Download stopped.").and_then(|r| r);
            core.update(|s, _| {
                s.updates.phase = match result {
                    Ok(path) => Phase::Ready(path),
                    Err(e) => Phase::Failed(format!("Download failed. {e}")),
                }
            });
        });
    }
    /// Verify the installer again, then either replace this AppImage or hand
    /// the file to the system. Returns the path to open.
    pub(super) async fn install_update(self: &Arc<Self>) -> Result<Option<PathBuf>> {
        let (path, release) = {
            let mut s = self.lock();
            s.free("installing the update")?;
            let (Phase::Ready(path), Some(release)) = (&s.updates.phase, &s.updates.release) else {
                bail!("Download the update first.")
            };
            let ready = (path.clone(), release.clone());
            s.updates.phase = Phase::Installing;
            ready
        };
        self.update(|_, _| ());
        let image = release.name.ends_with(".AppImage");
        let target = update::running_image().filter(|_| image);
        let replaced = target.is_some();
        let file = path.clone();
        let result = tokio::task::spawn_blocking(move || {
            update::prepare(&file, &release, target.as_deref())
        })
        .await
        .context("Install stopped.")
        .and_then(|r| r);
        self.update(|s, _| {
            s.updates.phase = match &result {
                Ok(()) if replaced => Phase::Installed,
                Ok(()) => Phase::Ready(path.clone()),
                Err(e) => Phase::Failed(format!("Could not install the update. {e}")),
            }
        });
        result.map(|()| (!replaced).then_some(path))
    }
}

impl Studio {
    pub(super) fn remind_later(&mut self, core: &App) {
        if self.updates.busy() {
            return;
        }
        self.book.updates.reminder = update::now() + update::DAY;
        self.updates = Updates::default();
        self.save(core);
    }
}
