# DeepSearchLocal Workspace Rules

## Living Study Guide & Jargon Docs
- `docs/study_guide/` (`00_INDEX.md`–`12_tech_design_decisions.md`) and the module `*_jargon_explainer.md` files are maintained as living, line-anchored references.
- **Do not** silently rewrite study guide chapters or jargon explainers mid-task during code-editing turns unless the user explicitly asks.
- When the end-of-turn drift hook prompts you (or when the user asks to sync/check docs), use the `sync-study-docs` skill to update only the affected chapters, `#Lx-Ly` line anchors, and jargon files.
