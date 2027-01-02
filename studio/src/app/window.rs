//! The desktop shell: one window, native dialogs and a clean exit.
use super::*;
use tauri::{
    Emitter, Manager, RunEvent, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent,
    utils::config::Color,
};

#[derive(Serialize, Deserialize)]
struct Shape {
    width: f64,
    height: f64,
    maximized: bool,
}
impl Shape {
    fn read(home: &Path) -> Self {
        std::fs::read(home.join("window.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Self>(&b).ok())
            .filter(|s| (760. ..8000.).contains(&s.width) && (540. ..8000.).contains(&s.height))
            .unwrap_or(Self {
                width: 1240.,
                height: 820.,
                maximized: false,
            })
    }
    fn save(window: &tauri::Window, home: &Path) -> Option<()> {
        let maximized = window.is_maximized().ok()?;
        let mut shape = Self::read(home);
        if !maximized {
            let size = window
                .inner_size()
                .ok()?
                .to_logical::<f64>(window.scale_factor().ok()?);
            (shape.width, shape.height) = (size.width, size.height);
        }
        shape.maximized = maximized;
        std::fs::write(home.join("window.json"), serde_json::to_vec(&shape).ok()?).ok()
    }
}

// Only the embedded interface may load in this window.
fn local(url: &tauri::Url) -> bool {
    url.scheme() == "tauri"
        || (matches!(url.scheme(), "http" | "https") && url.host_str() == Some("tauri.localhost"))
}

fn open(app: &tauri::App, home: &Path, light: bool) -> tauri::Result<WebviewWindow> {
    let shape = Shape::read(home);
    let builder = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
        .title("Mosaic")
        .inner_size(shape.width, shape.height)
        .min_inner_size(760., 540.)
        .center()
        .maximized(shape.maximized)
        // Shown by `ready` after the first paint, so there is no blank flash.
        .visible(false)
        .background_color(if light {
            Color(0xf3, 0xf5, 0xf9, 0xff)
        } else {
            Color(0x0c, 0x11, 0x1d, 0xff)
        })
        .on_navigation(local);
    #[cfg(target_os = "macos")]
    let builder = builder
        .title_bar_style(tauri::TitleBarStyle::Overlay)
        .hidden_title(true);
    // The system draws the shadow, rounded corners and resize edges. The page
    // fills the whole client area and only supplies the caption buttons.
    #[cfg(not(target_os = "macos"))]
    let builder = builder.decorations(false).shadow(true);
    let window = builder.build()?;
    #[cfg(windows)]
    round_corners(&window);
    Ok(window)
}

// Windows 11 only rounds frameless windows that ask for it. Windows 10 has no
// rounded windows and ignores the request.
#[cfg(windows)]
fn round_corners(window: &WebviewWindow) {
    use windows_sys::Win32::Graphics::Dwm::{
        DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmSetWindowAttribute,
    };
    let Ok(hwnd) = window.hwnd() else { return };
    let style = DWMWCP_ROUND;
    // SAFETY: `hwnd` is this live window and `style` outlives the call.
    let result = unsafe {
        DwmSetWindowAttribute(
            hwnd.0,
            DWMWA_WINDOW_CORNER_PREFERENCE as u32,
            (&raw const style).cast(),
            size_of_val(&style) as u32,
        )
    };
    if result < 0 {
        eprintln!("Rounded corners are unavailable: {result:#x}");
    }
}

#[tauri::command]
fn ready(window: tauri::Window, app: tauri::State<App>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let _ = window.show();
    let _ = window.set_focus();
    let core = app.inner().clone();
    STARTED.call_once(|| {
        core.watch();
        if let Some(path) = std::env::args_os().nth(1) {
            let result = core.update(|s, c| s.import(c, path.into()));
            if let Err(e) = result {
                core.toast("error", e.to_string());
            }
        }
    });
}

pub fn launch(rt: Handle, home: PathBuf, book: Book) -> Result<()> {
    #[cfg(windows)]
    tauri::webview_version().map_err(|_| {
        anyhow::anyhow!(
            "Mosaic needs the Microsoft Edge WebView2 Runtime. Install it from https://go.microsoft.com/fwlink/p/?LinkId=2124703 and open Mosaic again."
        )
    })?;
    tauri::async_runtime::set(rt.clone());
    let light = book.theme == "light";
    let builder = tauri::Builder::default();
    #[cfg(windows)]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _, _| {
        if let Some(w) = app.get_webview_window("main") {
            let _ = w.unminimize();
            let _ = w.set_focus();
        }
    }));
    let folder = home.clone();
    let app = builder
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(move |app| {
            let handle = app.handle().clone();
            app.manage(Core::new(rt, home.clone(), book, move |name, value| {
                let _ = handle.emit(name, value);
            }));
            let window = open(app, &home, light)?;
            // Never leave an invisible process behind if the page fails.
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(6));
                if !window.is_visible().unwrap_or(true) {
                    let _ = window.show();
                }
            });
            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { .. } = event {
                Shape::save(window, &folder);
            }
        })
        .invoke_handler(tauri::generate_handler![
            ready,
            commands::snapshot,
            commands::thread,
            commands::setup,
            commands::new_thread,
            commands::rename_thread,
            commands::delete_thread,
            commands::draft,
            commands::send,
            commands::retry,
            commands::stop,
            commands::queue,
            commands::decide,
            commands::undo,
            commands::set_mode,
            commands::set_rule,
            commands::load,
            commands::unload,
            commands::remove_model,
            commands::revert_trial,
            commands::trial,
            commands::add,
            commands::clear_results,
            commands::download,
            commands::connect,
            commands::use_server,
            commands::set_server,
            commands::refresh,
            commands::set_ram_limit,
            commands::set_more_vram,
            commands::set_backend,
            commands::set_theme,
            commands::set_flag,
            commands::pick,
            commands::attach_project,
            commands::reveal,
            commands::open_link,
            commands::update_action,
        ])
        .build(tauri::generate_context!())?;
    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            // Dropping the worker lease here lets its guard free memory.
            handle.state::<App>().shutdown();
        }
    });
    Ok(())
}

/// A windowed executable has no console. Say why it could not start.
pub fn report(error: &anyhow::Error) {
    eprintln!("{error:#}");
    let text = format!("{error:#}");
    let result = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(move |app| {
            use tauri_plugin_dialog::{DialogExt, MessageDialogKind};
            let handle = app.handle().clone();
            app.dialog()
                .message(text)
                .title("Mosaic could not open")
                .kind(MessageDialogKind::Error)
                .show(move |_| handle.exit(1));
            Ok(())
        })
        .build(tauri::generate_context!());
    if let Ok(app) = result {
        app.run(|_, _| ());
    }
}
