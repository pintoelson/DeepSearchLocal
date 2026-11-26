import type {
  HealthResponse,
  ModelsResponse,
  ServiceName,
  SessionRecord,
  SessionSummary,
} from "./types";

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured) {
    return configured.replace(/\/+$/, "");
  }
  return "http://127.0.0.1:8000";
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch(`${getApiBaseUrl()}/health`, {
    cache: "no-store",
  });
  if (!resp.ok) {
    throw new Error(`Health probe failed (${resp.status})`);
  }
  return (await resp.json()) as HealthResponse;
}

export async function startService(
  service: ServiceName
): Promise<{ service: string; status: string; detail?: string | null }> {
  const resp = await fetch(`${getApiBaseUrl()}/api/services/${service}/start`, {
    method: "POST",
  });
  if (!resp.ok) {
    throw new Error(`Failed to start ${service} (${resp.status})`);
  }
  return (await resp.json()) as { service: string; status: string; detail?: string | null };
}

export async function fetchModels(): Promise<ModelsResponse> {
  const resp = await fetch(`${getApiBaseUrl()}/api/models`, {
    cache: "no-store",
  });
  if (!resp.ok) {
    throw new Error(`Failed to fetch models (${resp.status})`);
  }
  return (await resp.json()) as ModelsResponse;
}

export async function fetchSessions(): Promise<SessionSummary[]> {
  const resp = await fetch(`${getApiBaseUrl()}/api/sessions`, {
    cache: "no-store",
  });
  if (!resp.ok) {
    throw new Error(`Failed to fetch sessions (${resp.status})`);
  }
  return (await resp.json()) as SessionSummary[];
}

export async function fetchSessionById(sessionId: string): Promise<SessionRecord> {
  const resp = await fetch(
    `${getApiBaseUrl()}/api/sessions/${encodeURIComponent(sessionId)}`,
    { cache: "no-store" }
  );
  if (!resp.ok) {
    throw new Error(`Failed to load session ${sessionId} (${resp.status})`);
  }
  return (await resp.json()) as SessionRecord;
}

export async function deleteSessionById(sessionId: string): Promise<void> {
  const resp = await fetch(
    `${getApiBaseUrl()}/api/sessions/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" }
  );
  if (!resp.ok) {
    throw new Error(`Failed to delete session ${sessionId} (${resp.status})`);
  }
}

export async function exportMarkdownFile(filename: string, content: string): Promise<boolean> {
  if (isTauriRuntime()) {
    try {
      const [{ save }, { writeTextFile }] = await Promise.all([
        import("@tauri-apps/plugin-dialog"),
        import("@tauri-apps/plugin-fs"),
      ]);
      const targetPath = await save({
        defaultPath: filename,
        filters: [{ name: "Markdown", extensions: ["md"] }],
      });
      if (!targetPath) {
        return false;
      }
      await writeTextFile(targetPath, content);
      return true;
    } catch {
      // Fallback to Blob download if dialog plugin is unavailable
    }
  }

  const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
  return true;
}

export async function openPhoenixWindow(url: string): Promise<void> {
  if (isTauriRuntime()) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      await invoke("open_phoenix_window", { url });
      return;
    } catch {
      // Fall through to browser open if command fails
    }
  }
  window.open(url, "_blank", "noopener,noreferrer");
}
