use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{AppHandle, Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

struct BackendProcess(Mutex<Option<Child>>);

fn is_port_open(addr_str: &str) -> bool {
    if let Ok(addr) = addr_str.parse::<SocketAddr>() {
        return TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok();
    }
    false
}

fn find_project_root() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }

    for start in candidates {
        let mut cursor: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cursor {
            if dir.join("api").join("main.py").is_file() && dir.join("pyproject.toml").is_file() {
                return Some(dir.to_path_buf());
            }
            cursor = dir.parent();
        }
    }
    None
}

fn spawn_fastapi_backend() -> Option<Child> {
    if is_port_open("127.0.0.1:8000") {
        return None;
    }

    let root = find_project_root()?;
    let venv_uvicorn = root.join(".venv").join("bin").join("uvicorn");

    let mut cmd = if venv_uvicorn.is_file() {
        let mut c = Command::new(venv_uvicorn);
        c.args(["api.main:app", "--host", "127.0.0.1", "--port", "8000"]);
        c
    } else {
        let mut c = Command::new("uv");
        c.args([
            "run",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]);
        c
    };

    cmd.current_dir(&root)
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    cmd.spawn().ok()
}

#[tauri::command]
fn open_phoenix_window(app: AppHandle, url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://127.0.0.1:") || trimmed.starts_with("http://localhost:")) {
        return Err("Only local Arize Phoenix URLs are permitted".to_string());
    }

    let parsed: tauri::Url = trimmed
        .parse()
        .map_err(|err| format!("Invalid Phoenix trace URL: {err}"))?;

    if let Some(existing) = app.get_webview_window("phoenix-trace") {
        let _ = existing.navigate(parsed);
        let _ = existing.set_focus();
        return Ok(());
    }

    WebviewWindowBuilder::new(&app, "phoenix-trace", WebviewUrl::External(parsed))
        .title("Arize Phoenix Telemetry")
        .inner_size(1280.0, 820.0)
        .min_inner_size(800.0, 540.0)
        .build()
        .map_err(|err| format!("Failed to open Phoenix window: {err}"))?;

    Ok(())
}

fn terminate_gracefully(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid_str = child.id().to_string();
        let _ = Command::new("kill")
            .args(["-TERM", &pid_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();

        for _ in 0..25 {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    let _ = child.kill();
    let _ = child.wait();
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(BackendProcess(Mutex::new(None)))
        .setup(|app| {
            if let Some(child) = spawn_fastapi_backend() {
                let state = app.state::<BackendProcess>();
                if let Ok(mut guard) = state.0.lock() {
                    *guard = Some(child);
                };
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![open_phoenix_window])
        .build(tauri::generate_context!())
        .expect("error while building DeepSearch-Local desktop application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<BackendProcess>();
            if let Ok(mut guard) = state.0.lock() {
                if let Some(mut child) = guard.take() {
                    terminate_gracefully(&mut child);
                }
            };
        }
    });
}
