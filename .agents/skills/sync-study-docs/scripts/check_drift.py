#!/usr/bin/env python3
"""Detect code changes that may make docs/study_guide/ or *_jargon_explainer.md stale."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT_INFRA_FILES = {
    "pyproject.toml",
    "docker-compose.yml",
    ".env.example",
    "Modelfile",
}

STUDY_GUIDE_DIR = "docs/study_guide"

# Matches markdown links in docs/study_guide/*.md like [label](../../rag/chunking.py#L11-L253)
ANCHOR_RE = re.compile(r"\]\(((?:\.\./\.\./|\./)[^)#\s]+)#L(\d+)(?:-L(\d+))?\)")


@dataclass
class DriftReport:
    """Structured result of checking changed paths against study docs."""

    changed_source_files: list[str] = field(default_factory=list)
    edited_doc_files: list[str] = field(default_factory=list)
    affected_chapters: list[str] = field(default_factory=list)
    affected_jargon_files: list[str] = field(default_factory=list)
    unsynced_chapters: list[str] = field(default_factory=list)
    unsynced_jargon_files: list[str] = field(default_factory=list)
    broken_anchors: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "changed_source_files": self.changed_source_files,
            "edited_doc_files": self.edited_doc_files,
            "affected_chapters": self.affected_chapters,
            "affected_jargon_files": self.affected_jargon_files,
            "unsynced_chapters": self.unsynced_chapters,
            "unsynced_jargon_files": self.unsynced_jargon_files,
            "broken_anchors": self.broken_anchors,
        }


def normalize_rel_path(raw_path: str, repo_root: Path) -> str | None:
    """Normalize a file path to POSIX relative form under repo_root."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            rel = candidate.resolve().relative_to(repo_root.resolve())
        except ValueError:
            return None
    else:
        rel = candidate
    posix = rel.as_posix().lstrip("./")
    return posix or None


def is_doc_file(rel_path: str) -> bool:
    """Return True if rel_path is a study guide chapter or module jargon file."""
    if rel_path.startswith(f"{STUDY_GUIDE_DIR}/") and rel_path.endswith(".md"):
        return True
    return rel_path.endswith("_jargon_explainer.md")


def map_source_to_docs(rel_path: str) -> tuple[list[str], list[str]]:
    """Map a relative source file path to (study_guide_chapters, jargon_files)."""
    if is_doc_file(rel_path):
        return [], []

    if rel_path in ROOT_INFRA_FILES:
        return [f"{STUDY_GUIDE_DIR}/01_infra_and_config.md"], []

    if rel_path.startswith("mcp_server/"):
        return (
            [f"{STUDY_GUIDE_DIR}/02_tools_and_mcp.md"],
            ["mcp_server/mcp_server_jargon_explainer.md"],
        )

    if rel_path.startswith("rag/"):
        return (
            [f"{STUDY_GUIDE_DIR}/03_rag_engine.md"],
            ["rag/rag_jargon_explainer.md"],
        )

    if rel_path.startswith("agent/nodes/"):
        return (
            [f"{STUDY_GUIDE_DIR}/05_agent_nodes.md"],
            ["agent/agent_jargon_explainer.md"],
        )

    if rel_path.startswith("agent/"):
        return (
            [f"{STUDY_GUIDE_DIR}/04_agent_core.md"],
            ["agent/agent_jargon_explainer.md"],
        )

    if rel_path.startswith("telemetry/"):
        return (
            [f"{STUDY_GUIDE_DIR}/06_telemetry.md"],
            ["telemetry/llmops_jargon_explainer.md"],
        )

    if rel_path.startswith("api/"):
        return (
            [f"{STUDY_GUIDE_DIR}/07_api_backend.md"],
            ["api/api_jargon_explainer.md"],
        )

    if rel_path.startswith("web/lib/") and rel_path.endswith(".test.ts"):
        return [f"{STUDY_GUIDE_DIR}/11_verification_and_tests.md"], []

    if rel_path.startswith("web/"):
        return (
            [f"{STUDY_GUIDE_DIR}/08_web_and_tauri.md"],
            ["web/web_jargon_explainer.md"],
        )

    if rel_path.startswith("src-tauri/"):
        return (
            [f"{STUDY_GUIDE_DIR}/08_web_and_tauri.md"],
            ["src-tauri/tauri_jargon_explainer.md"],
        )

    if rel_path.startswith("finetuning/"):
        return (
            [f"{STUDY_GUIDE_DIR}/09_finetuning_pipeline.md"],
            ["finetuning/finetuning_jargon_explainer.md"],
        )

    if rel_path.startswith("eval/") and not rel_path.startswith("eval/results/"):
        return (
            [f"{STUDY_GUIDE_DIR}/10_evaluation_suite.md"],
            [
                "eval/eval_jargon_explainer.md",
                "eval/ragas_jargon_explainer.md",
            ],
        )

    if rel_path.startswith("tests/"):
        return [f"{STUDY_GUIDE_DIR}/11_verification_and_tests.md"], []

    return [], []


def get_git_changed_paths(repo_root: Path) -> list[str]:
    """Return modified, staged, and untracked (non-ignored) relative paths from git."""
    paths: set[str] = set()
    commands = [
        ["git", "diff", "--name-only", "HEAD"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ]
    for cmd in commands:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line:
                    paths.add(line)
    return sorted(paths)


def check_anchors(repo_root: Path, chapter_paths: list[str]) -> list[dict[str, object]]:
    """Verify #Lx-Ly line anchors inside the given study guide chapters."""
    broken: list[dict[str, object]] = []
    line_count_cache: dict[Path, int | None] = {}

    for rel_chapter in chapter_paths:
        chapter_file = repo_root / rel_chapter
        if not chapter_file.is_file():
            continue
        text = chapter_file.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for match in ANCHOR_RE.finditer(line):
                raw_target, start_str, end_str = match.groups()
                target_file = (chapter_file.parent / raw_target).resolve()
                start_line = int(start_str)
                end_line = int(end_str) if end_str else start_line

                if target_file not in line_count_cache:
                    if target_file.is_file():
                        with target_file.open("r", encoding="utf-8", errors="replace") as fh:
                            line_count_cache[target_file] = sum(1 for _ in fh)
                    else:
                        line_count_cache[target_file] = None

                total_lines = line_count_cache[target_file]
                try:
                    target_rel = target_file.relative_to(repo_root.resolve()).as_posix()
                except ValueError:
                    target_rel = raw_target

                if total_lines is None:
                    broken.append(
                        {
                            "chapter": rel_chapter,
                            "chapter_line": line_no,
                            "target": target_rel,
                            "anchor": f"L{start_line}" + (f"-L{end_line}" if end_str else ""),
                            "reason": "target file missing",
                        }
                    )
                elif start_line < 1 or end_line < start_line or end_line > total_lines:
                    broken.append(
                        {
                            "chapter": rel_chapter,
                            "chapter_line": line_no,
                            "target": target_rel,
                            "anchor": f"L{start_line}" + (f"-L{end_line}" if end_str else ""),
                            "reason": f"out of range (file has {total_lines} lines)",
                        }
                    )
    return broken


def analyze_paths(
    raw_paths: list[str],
    repo_root: Path,
    verify_anchors: bool = False,
) -> DriftReport:
    """Analyze a list of changed paths and return a DriftReport."""
    report = DriftReport()
    chapters_set: set[str] = set()
    jargon_set: set[str] = set()
    edited_docs_set: set[str] = set()
    changed_sources_set: set[str] = set()

    for raw in raw_paths:
        rel = normalize_rel_path(raw, repo_root)
        if not rel:
            continue
        if is_doc_file(rel):
            edited_docs_set.add(rel)
            continue
        chapters, jargons = map_source_to_docs(rel)
        if chapters or jargons:
            changed_sources_set.add(rel)
            chapters_set.update(chapters)
            jargon_set.update(jargons)

    report.changed_source_files = sorted(changed_sources_set)
    report.edited_doc_files = sorted(edited_docs_set)
    report.affected_chapters = sorted(chapters_set)
    report.affected_jargon_files = sorted(jargon_set)
    report.unsynced_chapters = sorted(chapters_set - edited_docs_set)
    report.unsynced_jargon_files = sorted(jargon_set - edited_docs_set)

    if verify_anchors:
        chapters_to_check = report.affected_chapters
        if not chapters_to_check:
            chapters_to_check = sorted(
                p.relative_to(repo_root).as_posix()
                for p in (repo_root / STUDY_GUIDE_DIR).glob("*.md")
            )
        report.broken_anchors = check_anchors(repo_root, chapters_to_check)

    return report


def format_markdown(report: DriftReport) -> str:
    """Render a concise human-readable drift report."""
    lines: list[str] = []
    if not report.changed_source_files and not report.broken_anchors:
        return "No study guide or jargon drift detected."

    if report.changed_source_files:
        lines.append("**Changed mapped source files:**")
        for path in report.changed_source_files:
            lines.append(f"- `{path}`")

    if report.unsynced_chapters:
        lines.append("\n**Potentially outdated study guide chapters:**")
        for path in report.unsynced_chapters:
            lines.append(f"- `{path}`")

    if report.unsynced_jargon_files:
        lines.append("\n**Potentially outdated jargon files:**")
        for path in report.unsynced_jargon_files:
            lines.append(f"- `{path}`")

    if report.broken_anchors:
        lines.append("\n**Out-of-range `#Lx-Ly` anchors:**")
        for item in report.broken_anchors:
            lines.append(
                f"- `{item['chapter']}:{item['chapter_line']}` -> "
                f"`{item['target']}#{item['anchor']}` ({item['reason']})"
            )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check study guide and jargon doc drift.")
    parser.add_argument("--repo-root", default=".", help="Repository root path")
    parser.add_argument("--paths", nargs="*", default=[], help="Specific changed file paths")
    parser.add_argument("--git-diff", action="store_true", help="Include git uncommitted/untracked files")
    parser.add_argument("--check-anchors", action="store_true", help="Validate #Lx-Ly line anchors")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    raw_paths = list(args.paths)
    if args.git_diff or not raw_paths:
        raw_paths.extend(get_git_changed_paths(repo_root))

    report = analyze_paths(raw_paths, repo_root, verify_anchors=args.check_anchors)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
