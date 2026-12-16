---
name: sync-study-docs
description: >-
  Use this skill when the user asks to sync, update, or check docs/study_guide/
  chapters or *_jargon_explainer.md files after code changes, or when the user
  confirms an end-of-turn drift prompt.
---

# Sync Study Guide & Jargon Explainers

Keep `docs/study_guide/` (`00_INDEX.md`–`12_tech_design_decisions.md`) and the
module `*_jargon_explainer.md` files accurate without rewriting unaffected
chapters.

## Steps

1. **Detect drifted docs and broken `#Lx-Ly` line anchors:**
   Run:
   ```bash
   python3 .agents/skills/sync-study-docs/scripts/check_drift.py --git-diff --check-anchors
   ```
   Review the reported chapters, jargon files, and out-of-range line anchors.

2. **Inspect the actual code changes:**
   Run `git diff` on the changed source files (or read any newly created files)
   so every edit you make to the docs is grounded in the current code.

3. **Update only the affected docs:**
   - **Study guide chapters (`docs/study_guide/`):** Update the **Ordered Reading
     Checklist** `#Lx-Ly` line ranges, symbol names, invariants, and design
     rationale (`Why`) for the changed blocks. Preserve the existing chapter
     structure and style.
   - **Jargon files (`*_jargon_explainer.md`):** Add, rename, or update entries
     only when new concepts, algorithms, config knobs, or architectural terms
     were introduced or changed.
   - **Index & Design Decisions (`00_INDEX.md`, `12_tech_design_decisions.md`):**
     Update only if file lists/line counts in `00_INDEX.md`, test counts, or
     high-level stack/architecture decisions changed.

4. **Verify all `#Lx-Ly` anchors:**
   Re-run:
   ```bash
   python3 .agents/skills/sync-study-docs/scripts/check_drift.py --git-diff --check-anchors
   ```
   Confirm `broken_anchors` is empty before finishing.
