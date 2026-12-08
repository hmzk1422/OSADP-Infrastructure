//! Tauri host for the SODOM terminal.
//!
//! The host owns the window only. Chart data, strategy metadata and experiment
//! supervision live in the Python backend (`sodom_backend`), which the shell
//! starts on launch and probes on load. Keeping the data plane out of Rust here
//! avoids duplicating UETS access in a second language.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::Manager;

struct Backend(std::sync::Arc<Mutex<Option<Child>>>);

fn looks_like_root(dir: &PathBuf) -> bool {
    dir.join("sodom_backend").join("api.py").is_file()
}

/// Locate the repository that owns `sodom_backend`, walking up from the
/// executable and then from the working directory. `SODOM_ROOT` wins if set.
fn find_project_root() -> Option<PathBuf> {
    if let Ok(value) = std::env::var("SODOM_ROOT") {
        let candidate = PathBuf::from(value);
        if looks_like_root(&candidate) {
            return Some(candidate);
        }
    }
    let starts = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|p| p.to_path_buf()))
        .into_iter()
        .chain(std::env::current_dir().ok());
    for start in starts {
        for dir in start.ancestors() {
            let candidate = dir.to_path_buf();
            if looks_like_root(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Spawn the backend unless one is already listening.
fn start_backend() -> Option<Child> {
    let root = find_project_root()?;
    let candidates: Vec<PathBuf> = if cfg!(windows) {
        vec![
            root.join("venv/Scripts/python.exe"),
            root.join(".venv/Scripts/python.exe"),
        ]
    } else {
        vec![root.join("venv/bin/python"), root.join(".venv/bin/python")]
    };
    let python = candidates
        .into_iter()
        .find(|path| path.is_file())
        .map(|path| path.as_os_str().to_owned())
        .unwrap_or_else(|| "python".into());

    Command::new(python)
        .args(["-m", "sodom_backend", "--port", "8787"])
        .current_dir(&root)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let child = start_backend();

    tauri::Builder::default()
        .manage(Backend(std::sync::Arc::new(Mutex::new(child))))
        .setup(|app| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.set_title("SODOM");
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                if let Some(state) = window.try_state::<Backend>() {
                    if let Ok(mut guard) = state.0.lock() {
                        if let Some(mut child) = guard.take() {
                            let _ = child.kill();
                        }
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running SODOM");
}
