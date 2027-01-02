//! The complete surface available to the interface.
use super::*;
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

type Reply<T> = std::result::Result<T, String>;
fn reply<T>(r: Result<T>) -> Reply<T> {
    r.map_err(|e| format!("{e:#}"))
}

#[tauri::command]
pub fn snapshot(app: State<App>) -> Value {
    app.lock().snapshot()
}
#[tauri::command]
pub fn thread(app: State<App>, id: u64) -> Reply<Value> {
    reply(app.lock().thread_view(id))
}
#[tauri::command(async)]
pub fn setup(app: State<App>, id: String, choice: Option<Choice>) -> Reply<Value> {
    reply(app.lock().setup_view(&id, choice))
}
#[tauri::command]
pub fn new_thread(app: State<App>) -> u64 {
    app.update(|s, _| s.new_thread())
}
#[tauri::command]
pub fn rename_thread(app: State<App>, id: u64, name: String) -> Reply<()> {
    reply(app.update(|s, core| {
        let t = s.book.thread(id)?;
        t.name = name.trim().chars().take(120).collect();
        t.rev += 1;
        s.save(core);
        Ok(())
    }))
}
#[tauri::command]
pub fn delete_thread(app: State<App>, id: u64) -> Reply<()> {
    reply(app.update(|s, core| s.delete_thread(core, id)))
}
#[tauri::command]
pub fn draft(app: State<App>, id: u64, text: String) {
    app.save_draft(id, text)
}
#[tauri::command]
pub fn send(app: State<App>, id: u64, text: String, confirmed: bool) -> Reply<Sent> {
    reply(app.update(|s, core| s.send(core, id, &text, confirmed)))
}
#[tauri::command]
pub fn retry(app: State<App>, id: u64) -> Reply<()> {
    reply(app.update(|s, core| s.retry(core, id)))
}
#[tauri::command]
pub fn stop(app: State<App>) {
    app.update(|s, core| s.stop(core))
}
#[tauri::command]
pub fn queue(app: State<App>, index: usize, text: String, now: bool) -> Reply<()> {
    reply(app.update(|s, core| {
        // The queue can advance between the click and this call.
        ensure!(
            s.queue.get(index).is_some_and(|q| q.1 == text),
            "That message was already sent."
        );
        if !now {
            s.queue.remove(index);
            return Ok(());
        }
        ensure!(
            !s.book.threads.iter().any(Thread::waiting),
            "Review the pending action first."
        );
        s.cancel();
        if let Some(item) = s.queue.remove(index) {
            s.queue.push_front(item);
        }
        s.next(core);
        Ok(())
    }))
}
#[tauri::command]
pub fn decide(app: State<App>, id: u64, allow: bool) -> Reply<()> {
    reply(app.update(|s, core| s.decide(core, id, allow)))
}
#[tauri::command]
pub fn undo(app: State<App>, id: u64, from: usize) -> Reply<()> {
    reply(app.update(|s, core| s.undo(core, id, from)))
}
#[tauri::command]
pub fn set_mode(app: State<App>, id: u64, mode: String) -> Reply<()> {
    reply(app.update(|s, core| s.set_mode(core, id, &mode)))
}
#[tauri::command]
pub fn set_rule(app: State<App>, id: u64, tool: String, policy: Policy) -> Reply<()> {
    reply(app.update(|s, core| s.set_rule(core, id, &tool, policy)))
}
#[tauri::command]
pub fn load(
    app: State<App>,
    id: String,
    choice: Option<Choice>,
    check: bool,
    original: bool,
) -> Reply<()> {
    reply(app.update(|s, core| s.load(core, &id, choice, check, original, false)))
}
#[tauri::command]
pub fn unload(app: State<App>) -> Reply<()> {
    reply(app.update(|s, core| s.unload(core)))
}
#[tauri::command]
pub fn remove_model(app: State<App>, id: String) -> Reply<()> {
    reply(app.update(|s, core| s.remove_model(core, &id)))
}
#[tauri::command]
pub fn revert_trial(app: State<App>, index: usize) {
    app.update(|s, core| {
        if let Some(t) = s.book.trials.get_mut(index) {
            t.cache = false;
        }
        s.save(core)
    })
}
#[tauri::command]
pub fn trial(app: State<App>, index: usize) -> Reply<String> {
    let s = app.lock();
    let trial = s
        .book
        .trials
        .get(index)
        .ok_or("This result was replaced.")?;
    serde_json::to_string_pretty(trial).map_err(|e| e.to_string())
}
/// A file, folder, Hugging Face link, or one of the built-in shortcuts.
#[tauri::command]
pub fn add(app: State<App>, source: String) -> Reply<()> {
    reply(app.update(|s, core| match source.as_str() {
        "local-qwen4" => {
            let path = s.local_qwen4.clone().context("Files not found")?;
            s.import(core, path)
        }
        "starter" => match s.starter.clone() {
            Some(path) => s.import(core, path),
            None => s.resolve(core, hub::SMALL.into()),
        },
        _ => s.resolve(core, source),
    }))
}
#[tauri::command]
pub fn clear_results(app: State<App>) {
    app.update(|s, _| s.remote.clear())
}
#[tauri::command]
pub fn download(app: State<App>, index: usize) -> Reply<()> {
    reply(app.update(|s, core| s.download(core, index)))
}
#[tauri::command]
pub fn connect(app: State<App>, port: u16) -> Reply<()> {
    reply(app.update(|s, core| s.connect(core, port)))
}
#[tauri::command]
pub fn use_server(app: State<App>, index: usize) -> Reply<()> {
    reply(app.update(|s, core| s.use_server(core, index)))
}
/// Change the local API server. Omitted fields keep their value.
#[tauri::command]
pub fn set_server(app: State<App>, change: Value) -> Reply<()> {
    reply(app.update(|s, core| {
        let mut next = serde_json::to_value(&s.book.server)?;
        for (k, v) in change.as_object().into_iter().flatten() {
            next[k] = v.clone();
        }
        let mut next: api::Options = serde_json::from_value(next)?;
        ensure!(next.port >= 1024, "Use a port between 1024 and 65535.");
        if change.get("key").is_some() {
            next.key = api::new_key()?;
        }
        s.book.server = next;
        s.restart_api(core);
        s.save(core);
        Ok(())
    }))
}
#[tauri::command]
pub fn refresh(app: State<App>) {
    app.update(|s, core| s.refresh(core))
}
#[tauri::command]
pub fn set_ram_limit(app: State<App>, gib: u32) {
    app.update(|s, core| {
        s.book.ram_limit_gib = gib;
        s.save(core)
    })
}
#[tauri::command]
pub fn set_more_vram(app: State<App>, on: bool) {
    app.update(|s, core| {
        s.book.more_vram = on;
        s.save(core)
    })
}
#[tauri::command]
pub fn set_backend(app: State<App>, backend: WindowsBackend) -> Reply<()> {
    reply(app.update(|s, core| s.choose_backend(core, backend)))
}
#[tauri::command]
pub fn set_theme(app: State<App>, theme: String) -> Reply<()> {
    if !matches!(theme.as_str(), "system" | "light" | "dark") {
        return Err("Unknown theme".into());
    }
    app.update(|s, core| {
        s.book.light = theme == "light";
        s.book.theme = theme;
        s.save(core)
    });
    Ok(())
}
#[tauri::command]
pub fn set_flag(app: State<App>, name: String, on: bool) -> Reply<()> {
    reply(app.update(|s, core| {
        match name.as_str() {
            "no_motion" => s.book.no_motion = on,
            "folded" => s.book.folded = on,
            "updates" => s.book.updates.disabled = !on,
            "pacing" if model::pace_storage() != on => model::toggle_storage_pacing()?,
            "pacing" => (),
            _ => bail!("Unknown preference"),
        }
        s.save(core);
        Ok(())
    }))
}

/// Native file dialogs. Returns false when the user cancels.
#[tauri::command]
pub async fn pick(
    handle: AppHandle,
    app: State<'_, App>,
    kind: String,
    thread: Option<u64>,
) -> Reply<bool> {
    let app = app.inner().clone();
    let dialog = handle.dialog().file();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let done = move |path: Option<tauri_plugin_dialog::FilePath>| {
        let _ = tx.send(path);
    };
    match kind.as_str() {
        "file" => dialog
            .set_title("Choose a GGUF model")
            .add_filter("GGUF model", &["gguf"])
            .pick_file(done),
        "folder" => dialog.set_title("Choose a model folder").pick_folder(done),
        "project" => dialog
            .set_title("Choose a project folder")
            .pick_folder(done),
        _ => return Err("Unknown picker".into()),
    }
    let Ok(Some(path)) = rx.await else {
        return Ok(false);
    };
    let path = path.into_path().map_err(|e| e.to_string())?;
    reply(app.update(|s, core| match thread {
        Some(id) => s.set_project(core, id, path),
        None => s.import(core, path),
    }))?;
    Ok(true)
}
#[tauri::command]
pub fn attach_project(app: State<App>, id: u64, path: PathBuf) -> Reply<()> {
    reply(app.update(|s, core| s.set_project(core, id, path)))
}
/// Show a known file. The interface cannot name arbitrary paths here.
#[tauri::command]
pub fn reveal(handle: AppHandle, app: State<App>, what: String, id: Option<String>) -> Reply<()> {
    let path = {
        let s = app.lock();
        match (what.as_str(), id) {
            ("model", Some(id)) => reply(s.model(&id))?.path.clone(),
            ("library", _) => s.home.join("library.json"),
            ("log", _) => s
                .engine
                .as_ref()
                .and_then(|e| e.run_dir.clone())
                .ok_or("No local worker is running.")?,
            _ => return Err("Nothing to show".into()),
        }
    };
    handle
        .opener()
        .reveal_item_in_dir(path)
        .map_err(|e| e.to_string())
}
#[tauri::command]
pub fn open_link(handle: AppHandle, url: String) -> Reply<()> {
    if !(url.starts_with("https://") || url.starts_with("http://")) || url.len() > 4096 {
        return Err("Only web links can be opened.".into());
    }
    handle
        .opener()
        .open_url(url, None::<&str>)
        .map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn update_action(handle: AppHandle, app: State<'_, App>, action: String) -> Reply<()> {
    let app = app.inner().clone();
    match action.as_str() {
        "check" => app.check_update(true),
        "download" => app.download_update(),
        "later" => app.update(|s, core| s.remind_later(core)),
        "install" => {
            if let Some(path) = reply(app.install_update().await)? {
                let opener = handle.opener();
                if path.extension().is_some_and(|e| e == "AppImage") {
                    opener.reveal_item_in_dir(path).map_err(|e| e.to_string())?
                } else {
                    opener
                        .open_path(path.to_string_lossy(), None::<&str>)
                        .map_err(|e| e.to_string())?
                }
            }
        }
        _ => return Err("Unknown update action".into()),
    }
    Ok(())
}
