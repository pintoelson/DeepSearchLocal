# Technical Explainer: Tauri v2 Desktop Shell, Sidecar Lifecycle & Native IPC

This document breaks down the desktop architecture, Rust backend process management, inter-process communication (IPC), capability-based security model, and static bundling behind the **Tauri v2 Desktop Workbench** (`src-tauri/`) of DeepSearch-Local.

---

> [!NOTE]
> **Implementation Status: Implemented — Desktop Application Shell (`src-tauri/`)**  
> The Tauri v2 Rust wrapper (`src-tauri/src/lib.rs`, `src-tauri/src/main.rs`), capability permissions (`src-tauri/capabilities/default.json`), build configuration (`src-tauri/tauri.conf.json`), and Next.js bridge (`web/lib/api-client.ts`) are implemented.

---

## 1. The Core Architectural Challenge: Local AI Desktop Packaging

Running DeepSearch-Local inside a browser tab (`http://localhost:3000`) requires manually launching two separate servers (`uvicorn api.main:app` and `npm run dev`), keeping terminals open, and handling browser download prompts or popup blockers when opening Arize Phoenix traces.

Wrapping the Next.js workbench in **Tauri v2** solves three desktop UX and systems engineering problems:
1. **Zero-Node Production Distribution:** Instead of shipping an Electron bundle with an embedded Chromium + Node.js runtime (~150+ MB), Tauri compiles Next.js as a static HTML/JS/CSS bundle (`web/out`) and renders it in the OS native WebView (WebKitGTK on Linux, WebView2 on Windows, WKWebView on macOS).
2. **Automatic FastAPI Lifecycle Management:** On desktop startup, Rust probes `127.0.0.1:8000`, spawns `uvicorn api.main:app` if needed, and cleanly tears down the child process when the desktop window exits.
3. **Native OS Integration:** Exposes sandboxed native file save dialogs (`.md` export) and dedicated secondary WebView windows for Arize Phoenix traces without browser popup blockers.

---

## 2. Static Frontend Export & Tauri Configuration (`tauri.conf.json`)

Because Tauri serves static assets from disk (`frontendDist`) rather than running a Node.js SSR server, the Next.js workbench is compiled via `output: "export"` into `web/out`.

```mermaid
flowchart LR
    BuildCmd["beforeBuildCommand:\nnpm --prefix web run build"] --> StaticOut["../web/out\n(Static HTML/JS/CSS)"]
    StaticOut --> TauriShell["Tauri v2 Native WebView\n(main window: 1440x900, min 1024x680)"]
    TauriShell -->|HTTP/SSE| FastAPI["FastAPI Backend\n127.0.0.1:8000"]
    TauriShell -->|Tauri IPC invoke| RustCore["Rust Host (src-tauri/src/lib.rs)"]
```

Key configuration values in `src-tauri/tauri.conf.json`:
- **Product & Identifier:** `DeepSearch-Local` (`org.deepsearch.local`, version `0.1.0`).
- **Build Pipeline:** `beforeBuildCommand: "npm --prefix web run build"` -> `frontendDist: "../web/out"`.
- **Main Window (`label: "main"`):** `1440x900` initial size (`minWidth: 1024`, `minHeight: 680`, `resizable: true`).
- **Bundle:** `active: false` during local development (`cargo tauri dev`), using `icons/icon.png`.

---

## 3. Managed FastAPI Backend Lifecycle (`src-tauri/src/lib.rs`)

When the Tauri app starts (`setup` hook), Rust executes `spawn_fastapi_backend()` to guarantee the Python orchestrator is running without stealing an already-active dev server:

```mermaid
sequenceDiagram
    autonumber
    participant Tauri as Tauri Setup Hook
    participant Port as TcpStream (127.0.0.1:8000)
    participant FS as find_project_root()
    participant Child as uvicorn api.main:app

    Tauri->>Port: TcpStream::connect_timeout(250ms)
    alt Port 8000 already open
        Port-->>Tauri: Ok -> Reuse existing backend (BackendProcess = None)
    else Port 8000 closed
        Tauri->>FS: Walk parent dirs for api/main.py + pyproject.toml
        FS-->>Tauri: Project root path
        Tauri->>Child: Spawn .venv/bin/uvicorn (or fallback: uv run uvicorn)
        Note over Tauri,Child: Handle stored in Mutex<Option<Child>>
    end
    Note over Tauri,Child: On RunEvent::Exit -> terminate_gracefully() (SIGTERM 2.5s, then SIGKILL)
```

### Key Implementation Details in `src-tauri/src/lib.rs`:
- **Non-Invasive Port Probing (`is_port_open`):** Attempts a `250 ms` `TcpStream::connect_timeout` to `127.0.0.1:8000`. If a developer already started FastAPI manually, Tauri leaves it untouched (`BackendProcess(Mutex<Option<Child>>)` stays `None`).
- **Workspace Discovery (`find_project_root`):** Walks ancestor directories from `current_dir()` and `current_exe()` until it finds both `api/main.py` and `pyproject.toml`.
- **Virtualenv-First Spawn (`spawn_fastapi_backend`):** Prefers `.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000` directly for fast cold-start, falling back to `uv run uvicorn` if `.venv` is absent. Stdout/stderr are silenced (`Stdio::null()`).
- **Graceful Shutdown (`terminate_gracefully` on `RunEvent::Exit`):** On Unix, sends `kill -TERM <pid>` and polls `child.try_wait()` for up to `25 × 100 ms` (`2.5 s`) so FastAPI's lifespan handler can cleanly shut down embedded Arize Phoenix and session-owned services before falling back to `child.kill()` (`SIGKILL`).

---

## 4. Tauri IPC Commands & Multi-Window Telemetry

Frontend TypeScript code detects the desktop host using `isTauriRuntime()` (`"__TAURI_INTERNALS__" in window` in `web/lib/api-client.ts`) and invokes Rust commands over Tauri's IPC bridge.

### `open_phoenix_window(app: AppHandle, url: String)`
Triggered when the user clicks **"View Execution Trace"** in the workbench:
1. **Localhost Origin Validation:** Strictly rejects any URL that does not begin with `http://127.0.0.1:` or `http://localhost:` (`Err("Only local Arize Phoenix URLs are permitted")`), preventing arbitrary external navigation via IPC.
2. **Window Reuse:** If a window labeled `"phoenix-trace"` already exists (`app.get_webview_window("phoenix-trace")`), navigates it to the new trace URL and focuses it (`set_focus()`).
3. **New Secondary WebView:** Otherwise constructs a dedicated `WebviewWindowBuilder` window (`"Arize Phoenix Telemetry"`, `1280x820`, min `800x540`) loading `WebviewUrl::External(parsed)`.

---

## 5. Capability-Based Security (`capabilities/default.json`)

Tauri v2 enforces a **least-privilege ACL (Access Control List)** rather than exposing Node/OS APIs globally to the WebView. `src-tauri/capabilities/default.json` grants permissions strictly to windows `["main", "phoenix-trace"]`:

| Permission | Plugin / Crate | Purpose in DeepSearch-Local |
| :--- | :--- | :--- |
| **`core:default`** | `tauri` core | Standard window lifecycle and IPC primitives. |
| **`dialog:allow-save`** | `tauri-plugin-dialog` (`@tauri-apps/plugin-dialog`) | Opens native OS "Save As" file picker in `exportMarkdownFile()`. |
| **`fs:allow-write-text-file`** | `tauri-plugin-fs` (`@tauri-apps/plugin-fs`) | Writes the exported `.md` research dossier to the user-chosen path. |

If either plugin fails or the app is running in a standard browser tab, `exportMarkdownFile()` in `web/lib/api-client.ts` transparently falls back to a standard `Blob` anchor download.

---

## 6. Module Reference

| File Path | Language / Format | Responsibility |
| :--- | :--- | :--- |
| `src-tauri/Cargo.toml` | Rust Manifest | Defines `deepsearch-local-desktop` crate (`tauri` v2, `tauri-plugin-dialog`, `tauri-plugin-fs`, `serde`). |
| `src-tauri/tauri.conf.json` | JSON Config | Configures static `web/out` build hook, main window geometry, and `org.deepsearch.local` identifier. |
| `src-tauri/capabilities/default.json` | Tauri v2 ACL | Scopes `core:default`, `dialog:allow-save`, and `fs:allow-write-text-file` to `main` and `phoenix-trace`. |
| `src-tauri/src/main.rs` | Rust Entrypoint | Desktop binary entrypoint calling `deepsearch_local_desktop_lib::run()`. |
| `src-tauri/src/lib.rs` | Rust Core | Manages FastAPI `uvicorn` sidecar spawn/teardown and `open_phoenix_window` IPC command. |

---

## 7. Summary Jargon Cheat Sheet

| Jargon Term | Plain English Definition | Role in DeepSearch-Local |
| :--- | :--- | :--- |
| **Tauri v2** | Rust-based desktop app framework pairing a system WebView with native OS hooks. | Packages the Next.js workbench as a lightweight native desktop app without Electron. |
| **Static Export (`web/out`)** | Pre-compiling a Next.js app into pure HTML/CSS/JS files with no Node.js server. | Loaded directly by Tauri via `frontendDist: "../web/out"`. |
| **Sidecar / Managed Child Process** | Background OS subprocess spawned and supervised by the desktop host application. | `src-tauri/src/lib.rs` spawns `uvicorn api.main:app` on `:8000` if not already running. |
| **IPC (`#[tauri::command]`)** | Typed bridge letting frontend TypeScript call Rust functions asynchronously. | Powers `open_phoenix_window` via `invoke("open_phoenix_window", { url })`. |
| **Capability / ACL** | Explicit JSON allowlist restricting which WebView windows can invoke plugins. | `capabilities/default.json` limits file-save dialogs and disk writes to trusted windows. |
| **`Mutex<Option<Child>>`** | Thread-safe Rust lock guarding an optional spawned subprocess handle. | Tracks ownership of the FastAPI `uvicorn` child process across setup and exit events. |
| **`SIGTERM` Graceful Shutdown** | Polite Unix termination signal giving a process time to run cleanup handlers. | Gives FastAPI `2.5 s` on `RunEvent::Exit` to close Arize Phoenix cleanly before `SIGKILL`. |
| **`__TAURI_INTERNALS__`** | Global runtime marker injected by Tauri into the WebView `window` object. | Checked by `isTauriRuntime()` in `web/lib/api-client.ts` to switch between native and web APIs. |
