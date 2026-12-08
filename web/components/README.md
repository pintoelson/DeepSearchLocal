# Web Components Directory

Implemented UI components for the DeepSearch-Local Research Workbench (`web/components/workbench/`):
- `TopBar.tsx`: Left/right drawer toggles, Obsidian/Paper reading theme switcher, Arize Phoenix trace deep-link, and Markdown/PDF export actions.
- `LeftSidebar.tsx`: Saved session history list (with delete action) and clickable report outline navigation.
- `ReportCanvas.tsx`: Streamed Markdown renderer (`react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `remarkCitations`), Obsidian/Paper themes, and Rendered/Raw view toggle.
- `CitationPopover.tsx`: Click-to-open citation badge popover displaying citation number, source title, hostname link, and extracted evidence snippet.
- `AgentInspector.tsx`: Right-hand inspector with Pipeline steps, Sources/Chunks browser, and Live Logs tabs.
- `ComposerBar.tsx`: Research prompt composer with `max_iterations` depth selector, `retain_collection` toggle, provider picker trigger, and stream abort control.
- `StatusBar.tsx`: Live infrastructure health indicators (`ollama`, `qdrant`, `telemetry`) with one-click service start/retry buttons.
- `ProviderModal.tsx`: Model and provider configuration dialog (`ollama`, `openrouter`, `openai`, `anthropic`, `custom`).
