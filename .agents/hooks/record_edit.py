#!/usr/bin/env python3
"""PostToolUse hook: record edited file paths for end-of-turn study doc drift checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _state_file(payload: dict) -> Path | None:
    artifact_dir = payload.get("artifactDirectoryPath")
    conv_id = payload.get("conversationId") or "default"
    if not artifact_dir:
        return None
    safe_id = "".join(ch for ch in conv_id if ch.isalnum() or ch in ("-", "_")) or "default"
    scratch_dir = Path(artifact_dir) / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return scratch_dir / f"doc_sync_{safe_id}.json"


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        print("{}")
        return 0

    try:
        if payload.get("error"):
            print("{}")
            return 0

        tool_call = payload.get("toolCall") or {}
        args = tool_call.get("args") or {}
        raw_path = args.get("Path") or args.get("path")
        if not raw_path:
            print("{}")
            return 0

        state_path = _state_file(payload)
        if state_path is None:
            print("{}")
            return 0

        state = {"editedPaths": []}
        if state_path.is_file():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("editedPaths"), list):
                    state = loaded
            except Exception:
                pass

        if raw_path not in state["editedPaths"]:
            state["editedPaths"].append(raw_path)

        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass

    print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
