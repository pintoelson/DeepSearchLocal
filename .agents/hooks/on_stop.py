#!/usr/bin/env python3
"""Stop hook: prompt the user if code edited this turn may outdate study guide or jargon docs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "skills" / "sync-study-docs" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_drift import analyze_paths  # noqa: E402


def _state_file(payload: dict) -> Path | None:
    artifact_dir = payload.get("artifactDirectoryPath")
    conv_id = payload.get("conversationId") or "default"
    if not artifact_dir:
        return None
    safe_id = "".join(ch for ch in conv_id if ch.isalnum() or ch in ("-", "_")) or "default"
    return Path(artifact_dir) / "scratch" / f"doc_sync_{safe_id}.json"


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return 0

    try:
        if payload.get("continuationActive"):
            print("{}")
            return 0

        if payload.get("terminationReason") != "NO_TOOL_CALL":
            print("{}")
            return 0

        state_path = _state_file(payload)
        if state_path is None or not state_path.is_file():
            print("{}")
            return 0

        state = json.loads(state_path.read_text(encoding="utf-8"))
        edited_paths = state.get("editedPaths") or []

        # Reset turn state immediately so future turns start clean.
        state["editedPaths"] = []
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        if not edited_paths:
            print("{}")
            return 0

        cwd = payload.get("cwd")
        if not cwd:
            workspace_paths = payload.get("workspacePaths") or []
            cwd = workspace_paths[0] if workspace_paths else "."
        repo_root = Path(cwd).resolve()

        report = analyze_paths(edited_paths, repo_root, verify_anchors=True)
        unsynced_docs = report.unsynced_chapters + report.unsynced_jargon_files
        if not unsynced_docs:
            print("{}")
            return 0

        changed_str = ", ".join(report.changed_source_files[:6])
        if len(report.changed_source_files) > 6:
            changed_str += f" (+{len(report.changed_source_files) - 6} more)"

        docs_str = ", ".join(unsynced_docs)
        anchor_note = ""
        if report.broken_anchors:
            anchor_note = (
                f" Note: {len(report.broken_anchors)} `#Lx-Ly` line anchor(s) in "
                "those chapters are now out of range."
            )

        reason = (
            f"Code files mapped to study docs were edited this turn ({changed_str}), "
            f"leaving these docs potentially outdated: {docs_str}.{anchor_note} "
            "Before ending your response, briefly list those affected study guide "
            "chapters and jargon files for the user and ask if they want you to sync "
            "them now (using the `sync-study-docs` skill) or wait until they finish "
            "their current batch of changes. Do not edit any docs unless the user asks."
        )
        print(json.dumps({"decision": "continue", "reason": reason}))
        return 0
    except Exception:
        print("{}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
