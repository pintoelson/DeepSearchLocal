"""Comparative evaluation runner for DeepSearch-Local.

Supports two evaluation modes:
1. `--mode tasks` (default): Single-turn capability benchmark comparing Base vs Fine-Tuned SLM
   across Tool Calling, Grounded Synthesis, Query Decomposition, and Gap Reflection.
2. `--mode agent`: Full Section 4.x end-to-end LangGraph agent harness benchmark using
   section-level native Ragas metrics (Faithfulness, Answer Relevancy, Context Precision
   without reference) alongside deterministic citation precision, unique citations,
   citation diversity, latency, and cost metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from eval.agent_harness import AgentTargetConfig, DeepSearchAgentHarness, parse_target_spec
from eval.llm_judge import FallbackJudge
from eval.metrics import (
    evaluate_gap_reflection,
    evaluate_grounded_synthesis,
    evaluate_query_decomposition,
    evaluate_tool_calling,
)
from eval.model_runner import (
    BaseModelRunner,
    GenerationResult,
    HuggingFaceRunner,
    MockRunner,
    OllamaRunner,
)
from eval.ragas_evaluator import RagasEvaluator

console = Console()
logger = logging.getLogger(__name__)


# ==============================================================================
# Mode 1: Single-Turn Task Benchmark (`--mode tasks`)
# ==============================================================================


def load_benchmark_dataset(
    dataset_path: str = "./eval/test_dataset_tasks.jsonl",
    tasks: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load and filter single-turn benchmark prompts from JSONL file."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at {path}")

    records: list[dict[str, Any]] = []
    task_counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            item = json.loads(line_str)
            item_task = item.get("task", "")

            if tasks and "all" not in tasks and item_task not in tasks:
                continue

            current_count = task_counts.get(item_task, 0)
            if limit and current_count >= limit:
                continue

            records.append(item)
            task_counts[item_task] = current_count + 1

    return records


def evaluate_task_response(
    task: str,
    response_text: str,
    item: dict[str, Any],
) -> dict[str, Any]:
    """Run task-specific deterministic metric evaluators."""
    if task == "tool_calling":
        allowed = item.get("allowed_tools", ["web_search", "fetch_page_markdown"])
        required = item.get("required_tool")
        return evaluate_tool_calling(response_text, allowed_tools=allowed, required_tool=required)

    elif task == "grounded_synthesis":
        chunks = item.get("context_chunks", [])
        return evaluate_grounded_synthesis(response_text, context_chunks=chunks)

    elif task == "query_decomposition":
        return evaluate_query_decomposition(response_text)

    elif task == "gap_reflection":
        expected_gaps = item.get("expected_gaps", [])
        return evaluate_gap_reflection(response_text, expected_gaps=expected_gaps)

    return {"score": 0.0}


def run_benchmarks(
    backend: str = "hf",
    base_model_name: str | None = None,
    ft_model_name: str | None = None,
    dataset_path: str = "./eval/test_dataset_tasks.jsonl",
    tasks: list[str] | None = None,
    limit: int | None = None,
    use_judge: bool = True,
    output_dir: str = "./eval/results",
) -> dict[str, Any]:
    """Run single-turn automated benchmark suite comparing Base SLM vs Fine-Tuned SLM."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    console.print("\n[bold cyan]DeepSearch-Local: Base vs Fine-Tuned Task Evaluation Suite[/bold cyan]")
    console.print(f"Backend Engine:  [bold yellow]{backend.upper()}[/bold yellow]")
    console.print(f"Dataset Path:    [blue]{dataset_path}[/blue]")
    console.print(f"Tasks:           [green]{tasks or ['all']}[/green] (limit: {limit or 'none'})")
    console.print(
        f"LLM Judge:       {'[green]Enabled (RWTH-GPT / Gemini / OpenRouter)[/green]' if use_judge else '[yellow]Disabled (Heuristic only)[/yellow]'}\n"
    )

    base_runner: BaseModelRunner
    ft_runner: BaseModelRunner

    if backend == "ollama":
        base_name = base_model_name or "qwen2.5:3b"
        ft_name = ft_model_name or "deepsearch-3b:latest"
        console.print(f"Connecting to Ollama: Base='{base_name}', Fine-Tuned='{ft_name}'")
        base_runner = OllamaRunner(model_name=base_name)
        ft_runner = OllamaRunner(model_name=ft_name)

    elif backend == "mock":
        console.print("Using Deterministic Mock Runner (Offline Mode)")
        base_runner = MockRunner(model_name="mock-base-3b", is_finetuned=False)
        ft_runner = MockRunner(model_name="mock-deepsearch-3b", is_finetuned=True)

    else:  # 'hf'
        base_name = base_model_name or "Qwen/Qwen2.5-3B-Instruct"
        ft_adapter = ft_model_name or "./models/adapter_checkpoint"
        merged_path = "./models/deepsearch-slm-merged"

        if os.path.isdir(ft_adapter) and os.path.isfile(os.path.join(ft_adapter, "adapter_config.json")):
            console.print(f"HuggingFace Base Model: [bold]{base_name}[/bold]")
            console.print(f"Loading Model with LoRA Adapter: [bold]{ft_adapter}[/bold]")
            ft_runner = HuggingFaceRunner(
                model_path_or_name=base_name,
                adapter_path=ft_adapter,
                load_in_4bit=True,
                enable_adapter=True,
            )
            base_runner = HuggingFaceRunner(
                model_path_or_name=base_name,
                enable_adapter=False,
                shared_model=ft_runner.model,
                shared_tokenizer=ft_runner.tokenizer,
            )
        elif os.path.isdir(merged_path):
            ft_runner = HuggingFaceRunner(model_path_or_name=merged_path, load_in_4bit=True)
            base_runner = HuggingFaceRunner(model_path_or_name=base_name, load_in_4bit=True)
        else:
            base_runner = HuggingFaceRunner(model_path_or_name=base_name, load_in_4bit=True)
            ft_runner = HuggingFaceRunner(model_path_or_name=base_name, adapter_path=ft_adapter, load_in_4bit=True)

    judge = FallbackJudge(force_mock=(not use_judge))
    items = load_benchmark_dataset(dataset_path=dataset_path, tasks=tasks, limit=limit)
    console.print(f"Loaded [bold green]{len(items)}[/bold green] benchmark test items across tasks.\n")

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        item_id = item.get("id", f"item-{idx}")
        task = item.get("task", "general")
        topic = item.get("topic", "")
        system_prompt = item.get("system_prompt", "You are DeepSearch-Local, an expert autonomous deep research agent.")
        user_prompt = item.get("user_prompt", "")

        console.print(f"[{idx}/{len(items)}] Evaluating [bold]{item_id}[/bold] ([cyan]{task}[/cyan]): {topic[:60]}...")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            base_gen: GenerationResult = base_runner.generate(messages, max_tokens=512)
        except Exception as e:  # noqa: BLE001
            base_gen = GenerationResult(text=f"ERROR: {e}", latency_ms=0, output_tokens=0, tokens_per_second=0, model_name="base")

        try:
            ft_gen: GenerationResult = ft_runner.generate(messages, max_tokens=512)
        except Exception as e:  # noqa: BLE001
            ft_gen = GenerationResult(text=f"ERROR: {e}", latency_ms=0, output_tokens=0, tokens_per_second=0, model_name="ft")

        base_metrics = evaluate_task_response(task, base_gen.text, item)
        ft_metrics = evaluate_task_response(task, ft_gen.text, item)

        judge_eval = judge.evaluate_pair(
            task=task,
            topic=topic,
            user_prompt=user_prompt,
            response_base=base_gen.text,
            response_ft=ft_gen.text,
            context_data=item,
        )

        results.append({
            "id": item_id,
            "task": task,
            "topic": topic,
            "user_prompt": user_prompt,
            "base": {
                "text": base_gen.text,
                "latency_ms": base_gen.latency_ms,
                "tokens": base_gen.output_tokens,
                "tps": base_gen.tokens_per_second,
                "metrics": base_metrics,
                "judge_score": judge_eval.get("base_score", 3.0),
            },
            "finetuned": {
                "text": ft_gen.text,
                "latency_ms": ft_gen.latency_ms,
                "tokens": ft_gen.output_tokens,
                "tps": ft_gen.tokens_per_second,
                "metrics": ft_metrics,
                "judge_score": judge_eval.get("ft_score", 3.0),
            },
            "judge": judge_eval,
        })

    summary = aggregate_metrics(results)
    print_terminal_summary(summary)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_path / f"benchmark_results_{ts}.json"
    md_path = out_path / f"benchmark_report_{ts}.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    markdown_report = generate_markdown_report(summary, results)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(markdown_report)

    try:
        (out_path / "latest.md").write_text(markdown_report, encoding="utf-8")
        (out_path / "latest.json").write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not update latest benchmark symlinks/copies: %s", exc)

    return {"summary": summary, "results": results, "json_path": str(json_path), "md_path": str(md_path)}


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate aggregated scores per task and overall."""
    summary: dict[str, Any] = {
        "total_samples": len(results),
        "tasks": {},
        "judge_summary": {"base_wins": 0, "ft_wins": 0, "ties": 0},
        "performance": {
            "base_avg_latency_ms": 0.0,
            "ft_avg_latency_ms": 0.0,
            "base_avg_tps": 0.0,
            "ft_avg_tps": 0.0,
        },
    }
    if not results:
        return summary

    base_latencies, ft_latencies = [], []
    base_tps_list, ft_tps_list = [], []

    for r in results:
        task = r["task"]
        if task not in summary["tasks"]:
            summary["tasks"][task] = {
                "count": 0,
                "base_scores": [],
                "ft_scores": [],
                "base_judge_scores": [],
                "ft_judge_scores": [],
            }

        t_data = summary["tasks"][task]
        t_data["count"] += 1
        t_data["base_scores"].append(r["base"]["metrics"].get("score", 0.0))
        t_data["ft_scores"].append(r["finetuned"]["metrics"].get("score", 0.0))
        t_data["base_judge_scores"].append(r["base"]["judge_score"])
        t_data["ft_judge_scores"].append(r["finetuned"]["judge_score"])

        base_latencies.append(r["base"]["latency_ms"])
        ft_latencies.append(r["finetuned"]["latency_ms"])
        base_tps_list.append(r["base"]["tps"])
        ft_tps_list.append(r["finetuned"]["tps"])

        winner = r["judge"].get("winner", "tie")
        if winner == "finetuned":
            summary["judge_summary"]["ft_wins"] += 1
        elif winner == "base":
            summary["judge_summary"]["base_wins"] += 1
        else:
            summary["judge_summary"]["ties"] += 1

    for task, t_data in summary["tasks"].items():
        count = t_data["count"]
        t_data["base_avg_score"] = round(sum(t_data["base_scores"]) / count, 4)
        t_data["ft_avg_score"] = round(sum(t_data["ft_scores"]) / count, 4)
        t_data["score_improvement_pct"] = round(
            ((t_data["ft_avg_score"] - t_data["base_avg_score"]) / max(t_data["base_avg_score"], 0.001)) * 100, 1
        )
        t_data["base_avg_judge"] = round(sum(t_data["base_judge_scores"]) / count, 2)
        t_data["ft_avg_judge"] = round(sum(t_data["ft_judge_scores"]) / count, 2)

    total = len(results)
    summary["performance"]["base_avg_latency_ms"] = round(sum(base_latencies) / total, 1)
    summary["performance"]["ft_avg_latency_ms"] = round(sum(ft_latencies) / total, 1)
    summary["performance"]["base_avg_tps"] = round(sum(base_tps_list) / total, 1)
    summary["performance"]["ft_avg_tps"] = round(sum(ft_tps_list) / total, 1)
    return summary


def print_terminal_summary(summary: dict[str, Any]) -> None:
    """Print formatted comparative summary table in terminal."""
    table = Table(title="DeepSearch-Local Benchmark: Base vs Fine-Tuned SLM", header_style="bold magenta")
    table.add_column("Task Capability", style="cyan")
    table.add_column("Samples", justify="center")
    table.add_column("Base Score", justify="right")
    table.add_column("Fine-Tuned Score", justify="right")
    table.add_column("Delta (%)", justify="right")
    table.add_column("Base Judge (1-5)", justify="right")
    table.add_column("FT Judge (1-5)", justify="right")

    for task, data in summary.get("tasks", {}).items():
        delta = data["score_improvement_pct"]
        delta_str = f"+{delta}%" if delta > 0 else f"{delta}%"
        delta_style = "bold green" if delta > 0 else ("yellow" if delta == 0 else "red")
        table.add_row(
            task.replace("_", " ").title(),
            str(data["count"]),
            f"{data['base_avg_score']:.2f}",
            f"{data['ft_avg_score']:.2f}",
            f"[{delta_style}]{delta_str}[/{delta_style}]",
            f"{data['base_avg_judge']:.1f}",
            f"{data['ft_avg_judge']:.1f}",
        )
    console.print(table)


def generate_markdown_report(summary: dict[str, Any], results: list[dict[str, Any]]) -> str:
    """Generate comprehensive Markdown report for single-turn task benchmarks."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = [
        "# DeepSearch-Local: Base vs Fine-Tuned Benchmark Report",
        f"**Date:** {now_str}  ",
        f"**Evaluated Samples:** {summary.get('total_samples', 0)}  ",
        "## 1. Aggregate Scorecard\n",
        "| Task Capability | Samples | Base Score | Fine-Tuned Score | Delta (%) | Base Judge (1-5) | FT Judge (1-5) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for task, data in summary.get("tasks", {}).items():
        delta = data["score_improvement_pct"]
        delta_str = f"+{delta}%" if delta > 0 else f"{delta}%"
        md.append(
            f"| **{task.replace('_', ' ').title()}** | {data['count']} | {data['base_avg_score']:.2f} | "
            f"**{data['ft_avg_score']:.2f}** | **{delta_str}** | {data['base_avg_judge']:.1f} | **{data['ft_avg_judge']:.1f}** |"
        )
    md.append("\n---\n\n## 2. Side-by-Side Prompt & Response Inspection\n")
    for idx, r in enumerate(results, start=1):
        md.extend([
            f"### Sample {idx} [{r['task'].upper()}]: {r['topic']}",
            f"**Item ID:** `{r['id']}`  ",
            f"**Base Response:**\n```text\n{r['base']['text']}\n```\n",
            f"**Fine-Tuned Response:**\n```text\n{r['finetuned']['text']}\n```\n",
            "---\n",
        ])
    return "\n".join(md)


# ==============================================================================
# Mode 2: Full LangGraph Agent + Ragas Benchmark (`--mode agent`)
# ==============================================================================


def load_agent_dataset(
    dataset_path: str = "./eval/test_dataset.json",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load full-topic benchmark dataset (JSON array) for end-to-end Ragas evaluation."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Agent evaluation dataset not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError(f"Expected JSON list in {path}, got {type(data).__name__}")
    return data[:limit] if limit and limit > 0 else data


def _avg_metric(records: list[dict[str, Any]], path: tuple[str, ...]) -> float | None:
    vals: list[float] = []
    for rec in records:
        cur: Any = rec
        for key in path:
            if not isinstance(cur, dict):
                cur = None
                break
            cur = cur.get(key)
        if isinstance(cur, (int, float)):
            vals.append(float(cur))
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def aggregate_agent_results(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Ragas and deterministic agent metrics per model target."""
    by_target: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_target.setdefault(run["target_label"], []).append(run)

    summary: dict[str, Any] = {"total_runs": len(runs), "targets": {}}
    metric_keys = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "context_entity_recall",
        "factual_correctness",
        "aspect_critique_score",
        "citation_precision",
        "unmatched_citations",
        "citation_diversity",
        "chunk_coverage",
        "composite_score",
    ]
    section_keys = [
        "section_faithfulness",
        "section_answer_relevancy",
        "section_context_precision",
    ]

    for target_label, target_runs in by_target.items():
        agg: dict[str, Any] = {
            "topics_evaluated": len(target_runs),
            "avg_wall_clock_seconds": _avg_metric(target_runs, ("wall_clock_seconds",)) or 0.0,
            "avg_unique_citations": _avg_metric(target_runs, ("unique_citations",)) or 0.0,
            "avg_iterations": _avg_metric(target_runs, ("iterations",)) or 0.0,
            "metrics": {},
            "section_metrics": {},
        }
        for key in metric_keys:
            agg["metrics"][key] = _avg_metric(target_runs, ("evaluation", key))
        for skey in section_keys:
            agg["section_metrics"][skey] = _avg_metric(
                target_runs, ("evaluation", "section_averages", skey)
            )

        # Aggregate per-iteration checkpoints when present
        iter_keys_seen: set[int] = set()
        for r in target_runs:
            for k in (r.get("iteration_evaluations") or {}).keys():
                try:
                    iter_keys_seen.add(int(k))
                except ValueError:
                    pass
        if iter_keys_seen:
            by_iteration: dict[str, Any] = {}
            for iter_k in sorted(iter_keys_seen):
                sk = str(iter_k)
                iter_records = [
                    r["iteration_evaluations"][sk]
                    for r in target_runs
                    if sk in (r.get("iteration_evaluations") or {})
                ]
                iter_agg: dict[str, Any] = {
                    "topics_evaluated": len(iter_records),
                    "avg_wall_clock_seconds": _avg_metric(iter_records, ("wall_clock_seconds",)) or 0.0,
                    "avg_unique_citations": _avg_metric(iter_records, ("unique_citations",)) or 0.0,
                    "carried_forward_count": sum(1 for rec in iter_records if rec.get("carried_forward")),
                    "metrics": {},
                    "section_metrics": {},
                }
                for key in metric_keys:
                    iter_agg["metrics"][key] = _avg_metric(iter_records, ("evaluation", key))
                for skey in section_keys:
                    iter_agg["section_metrics"][skey] = _avg_metric(
                        iter_records, ("evaluation", "section_averages", skey)
                    )
                by_iteration[sk] = iter_agg
            agg["by_iteration"] = by_iteration

        summary["targets"][target_label] = agg

    all_iters = sorted({
        int(k)
        for data in summary["targets"].values()
        for k in (data.get("by_iteration") or {}).keys()
    })
    if all_iters:
        summary["checkpoint_iterations"] = all_iters

    return summary


def _fmt(val: float | None) -> str:
    return f"{val:.3f}" if isinstance(val, (int, float)) else "N/A"


def _has_reference_metrics(summary: dict[str, Any]) -> bool:
    """Return True if any evaluated target contains non-null reference-based Ragas metrics."""
    for data in summary.get("targets", {}).values():
        metrics = data.get("metrics", {})
        if any(
            metrics.get(key) is not None
            for key in ("context_recall", "context_entity_recall", "factual_correctness")
        ):
            return True
    return False


_SCORECARD_METRICS: tuple[tuple[str, str, int], ...] = (
    ("section_faithfulness", "max", 3),
    ("section_answer_relevancy", "max", 3),
    ("section_context_precision", "max", 3),
    ("citation_precision", "max", 3),
    ("unmatched_citations", "min", 3),
    ("avg_unique_citations", "max", 1),
    ("composite_score", "max", 3),
    ("avg_wall_clock_seconds", "min", 1),
)


def _extract_target_scorecard_values(
    data: dict[str, Any],
    iter_key: str | None = None,
) -> dict[str, Any] | None:
    """Extract normalized metric values for one target row (final or specific iteration)."""
    row_data = (data.get("by_iteration") or {}).get(iter_key) if iter_key is not None else data
    if not row_data:
        return None
    m = row_data.get("metrics") or {}
    sm = row_data.get("section_metrics") or {}
    return {
        "topics_evaluated": row_data["topics_evaluated"],
        "section_faithfulness": sm.get("section_faithfulness"),
        "section_answer_relevancy": sm.get("section_answer_relevancy"),
        "section_context_precision": sm.get("section_context_precision"),
        "citation_precision": m.get("citation_precision"),
        "unmatched_citations": m.get("unmatched_citations"),
        "avg_unique_citations": row_data.get("avg_unique_citations"),
        "composite_score": m.get("composite_score"),
        "avg_wall_clock_seconds": row_data.get("avg_wall_clock_seconds"),
        "carried_forward_count": row_data.get("carried_forward_count", 0) if iter_key is not None else 0,
    }


def _compute_column_best_values(
    summary_targets: dict[str, Any],
    iter_key: str | None = None,
) -> dict[str, float]:
    """Compute winning rounded value per scorecard metric when >=2 targets have values."""
    rows = [
        vals
        for data in summary_targets.values()
        if (vals := _extract_target_scorecard_values(data, iter_key=iter_key)) is not None
    ]
    best_by_col: dict[str, float] = {}
    for key, direction, decimals in _SCORECARD_METRICS:
        candidates = [
            round(float(r[key]), decimals)
            for r in rows
            if isinstance(r.get(key), (int, float))
        ]
        if len(candidates) >= 2:
            best_by_col[key] = min(candidates) if direction == "min" else max(candidates)
    return best_by_col


def _is_best_metric(
    val: float | int | None,
    key: str,
    best_by_col: dict[str, float],
    decimals: int,
) -> bool:
    return isinstance(val, (int, float)) and key in best_by_col and round(float(val), decimals) == best_by_col[key]


def print_agent_summary(summary: dict[str, Any]) -> None:
    """Print comparative section-level Ragas + deterministic Agent scorecard table to terminal."""
    table = Table(title="DeepSearch-Local Section-Level Ragas Agent Benchmark", header_style="bold cyan")
    table.add_column("Target Model", style="bold")
    table.add_column("Topics", justify="center")
    table.add_column("Sec. Faith.", justify="right")
    table.add_column("Sec. Ans. Rel.", justify="right")
    table.add_column("Sec. Ctx Prec.", justify="right")
    table.add_column("Cit. Prec.", justify="right")
    table.add_column("Unmatched", justify="right")
    table.add_column("Unique Cit.", justify="right")
    table.add_column("Composite", justify="right")
    table.add_column("Avg Time (s)", justify="right")

    targets_map = summary.get("targets", {})
    best_by_col = _compute_column_best_values(targets_map)

    def _rich_cell(val: float | None, key: str, decimals: int = 3) -> str:
        txt = f"{val:.1f}" if (decimals == 1 and isinstance(val, (int, float))) else _fmt(val)
        if _is_best_metric(val, key, best_by_col, decimals):
            return f"[bold green]{txt}[/bold green]"
        return txt

    for target_label, data in targets_map.items():
        vals = _extract_target_scorecard_values(data)
        if not vals:
            continue
        table.add_row(
            target_label,
            str(vals["topics_evaluated"]),
            _rich_cell(vals["section_faithfulness"], "section_faithfulness"),
            _rich_cell(vals["section_answer_relevancy"], "section_answer_relevancy"),
            _rich_cell(vals["section_context_precision"], "section_context_precision"),
            _rich_cell(vals["citation_precision"], "citation_precision"),
            _rich_cell(vals["unmatched_citations"], "unmatched_citations"),
            _rich_cell(vals["avg_unique_citations"], "avg_unique_citations", decimals=1),
            _rich_cell(vals["composite_score"], "composite_score"),
            _rich_cell(vals["avg_wall_clock_seconds"], "avg_wall_clock_seconds", decimals=1),
        )
    console.print(table)


def _render_scorecard_table_rows(
    summary_targets: dict[str, Any],
    iter_key: str | None = None,
) -> list[str]:
    """Render Markdown table rows for either final summary or a specific iteration checkpoint."""
    best_by_col = _compute_column_best_values(summary_targets, iter_key=iter_key)
    rows: list[str] = []
    for target_label, data in summary_targets.items():
        vals = _extract_target_scorecard_values(data, iter_key=iter_key)
        if not vals:
            continue
        suffix = "*" if vals["carried_forward_count"] else ""

        def _cell(val: float | None, key: str, decimals: int = 3) -> str:
            txt = f"{val:.1f}" if (decimals == 1 and isinstance(val, (int, float))) else _fmt(val)
            is_best = _is_best_metric(val, key, best_by_col, decimals)
            if suffix and val is not None:
                txt = f"{txt}\\{suffix}"
            return f"**{txt}** ★" if is_best else txt

        cells = [
            f"**{target_label}**",
            str(vals["topics_evaluated"]),
            _cell(vals["section_faithfulness"], "section_faithfulness"),
            _cell(vals["section_answer_relevancy"], "section_answer_relevancy"),
            _cell(vals["section_context_precision"], "section_context_precision"),
            _cell(vals["citation_precision"], "citation_precision"),
            _cell(vals["unmatched_citations"], "unmatched_citations"),
            _cell(vals["avg_unique_citations"], "avg_unique_citations", decimals=1),
            _cell(vals["composite_score"], "composite_score"),
            _cell(vals["avg_wall_clock_seconds"], "avg_wall_clock_seconds", decimals=1),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


def _extract_iter_metric_value(iter_data: dict[str, Any], metric_name: str) -> float | None:
    """Lookup a metric from either section_metrics or metrics inside an iteration summary."""
    if metric_name in ("section_faithfulness", "section_answer_relevancy", "section_context_precision"):
        return (iter_data.get("section_metrics") or {}).get(metric_name)
    return (iter_data.get("metrics") or {}).get(metric_name)


def generate_agent_markdown_report(summary: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    """Generate Markdown report summarizing section-level Ragas + deterministic agent evaluation results."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    headers = [
        "Target Model",
        "Topics",
        "Section Faithfulness",
        "Section Answer Relevancy",
        "Section Context Precision",
        "Citation Precision",
        "Unmatched Citations",
        "Unique Citations",
        "Composite",
        "Avg Time (s)",
    ]
    aligns = [":---"] + [":---:"] * (len(headers) - 1)

    lines = [
        "# DeepSearch-Local: Section-Level Ragas Agent Benchmark Report",
        f"**Date:** {now_str}  ",
        f"**Total Evaluated Runs:** {summary.get('total_runs', 0)}\n",
        "## 1. Section-Level Ragas & Deterministic Scorecard\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    targets_map = summary.get("targets", {})
    lines.extend(_render_scorecard_table_rows(targets_map))

    checkpoint_iters: list[int] = summary.get("checkpoint_iterations") or []
    if checkpoint_iters:
        iter_labels = [f"Iter {k}" for k in checkpoint_iters]
        delta_headers = ["Target Model", "Metric", *iter_labels, f"Δ ({checkpoint_iters[0]}→{checkpoint_iters[-1]})"]
        delta_aligns = [":---", ":---"] + [":---:"] * (len(iter_labels) + 1)
        lines.extend([
            "\n## 2. Iteration Progression Delta (Compact)\n",
            "| " + " | ".join(delta_headers) + " |",
            "| " + " | ".join(delta_aligns) + " |",
        ])

        tracked_metrics = [
            ("Composite", "composite_score"),
            ("Sec. Faithfulness", "section_faithfulness"),
            ("Sec. Ans. Relevancy", "section_answer_relevancy"),
            ("Sec. Ctx Precision", "section_context_precision"),
        ]
        any_carried = False
        for target_label, data in targets_map.items():
            by_iter = data.get("by_iteration") or {}
            for m_idx, (m_label, m_key) in enumerate(tracked_metrics):
                model_cell = f"**{target_label}**" if m_idx == 0 else ""
                vals: list[float | None] = []
                cells: list[str] = []
                for k in checkpoint_iters:
                    it_data = by_iter.get(str(k))
                    val = _extract_iter_metric_value(it_data, m_key) if it_data else None
                    vals.append(val)
                    carried = bool(it_data and it_data.get("carried_forward_count"))
                    if carried:
                        any_carried = True
                    cells.append(f"{_fmt(val)}{'*' if (carried and val is not None) else ''}")
                first_v, last_v = vals[0], vals[-1]
                delta_str = f"{(last_v - first_v):+.3f}" if (first_v is not None and last_v is not None) else "N/A"
                lines.append("| " + " | ".join([model_cell, m_label, *cells, delta_str]) + " |")

        if any_carried:
            lines.append("\n*\\*Includes topics that converged early and carried forward their final iteration's scores.*")

        lines.append("\n## 3. Full Metrics by Iteration\n")
        for k in checkpoint_iters:
            lines.extend([
                f"### Iteration {k}\n",
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(aligns) + " |",
            ])
            lines.extend(_render_scorecard_table_rows(targets_map, iter_key=str(k)))
            lines.append("")

    detail_section_num = 4 if checkpoint_iters else 2
    lines.append(f"\n## {detail_section_num}. Per-Topic Run Details\n")
    for idx, r in enumerate(runs, start=1):
        ev = r["evaluation"]
        sa = ev.get("section_averages", {})
        score_parts = [
            f"SecFaithfulness={_fmt(sa.get('section_faithfulness'))}",
            f"SecAnswerRelevancy={_fmt(sa.get('section_answer_relevancy'))}",
            f"SecContextPrecision={_fmt(sa.get('section_context_precision'))}",
            f"CitationPrecision={_fmt(ev.get('citation_precision'))}",
            f"UnmatchedCitations={ev.get('unmatched_citations', 0)}",
            f"CitationDiversity={_fmt(ev.get('citation_diversity'))}",
            f"Composite={_fmt(ev.get('composite_score'))}",
        ]

        lines.extend([
            f"### {idx}. [{r['topic_id']}] {r['topic']} — *{r['target_label']}*",
            f"- **Judge:** `{ev.get('judge_model')}` (`{ev.get('mode')}`) | **Wall Clock:** {r['wall_clock_seconds']}s | **Iterations:** {r['iterations']} | **Citations:** {r['unique_citations']}",
            f"- **Scores:** {', '.join(score_parts)}",
            "",
        ])

    return "\n".join(lines)


def _load_agent_checkpoint(checkpoint_file: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load previously completed (target_label, topic_id) runs from a JSONL checkpoint."""
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if not checkpoint_file.is_file():
        return completed
    for line in checkpoint_file.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        key = (str(rec.get("target_label", "")), str(rec.get("topic_id", "")))
        if key[0] and key[1]:
            completed[key] = rec
    return completed


async def _evaluate_iteration_checkpoints(
    evaluator: RagasEvaluator,
    run_data: dict[str, Any],
    checkpoint_iterations: tuple[int, ...],
    use_ragas: bool,
    target: AgentTargetConfig,
    skip_section_ragas: bool,
    reference_free: bool,
) -> dict[str, dict[str, Any]]:
    """Score captured synthesis snapshots at each target iteration, carrying forward on early exit."""
    snap_by_iter = {
        int(s["iteration"]): s for s in (run_data.get("iteration_snapshots") or [])
    }
    sorted_snaps = sorted(snap_by_iter.items())
    iter_evals: dict[str, dict[str, Any]] = {}
    evaluated_cache: dict[int, dict[str, Any]] = {}

    for iter_k in sorted(checkpoint_iterations):
        if iter_k in snap_by_iter:
            source_iter = iter_k
            snap = snap_by_iter[iter_k]
            carried = False
        else:
            prior = [(it, s) for it, s in sorted_snaps if it < iter_k]
            if not prior:
                continue
            source_iter, snap = prior[-1]
            carried = True

        if source_iter not in evaluated_cache:
            snap_eval = await evaluator.aevaluate_report(
                topic=run_data["topic"],
                report=snap["draft_report"],
                retrieved_contexts=snap["retrieved_contexts"],
                reference=None if reference_free else run_data.get("reference"),
                ground_truth_sources=snap["evidence_chunks"],
                citation_map=None,
                section_records=None if skip_section_ragas else snap["section_records"],
                run_ragas=use_ragas and target.provider != "mock",
            )
            evaluated_cache[source_iter] = {
                "source_iteration": source_iter,
                "wall_clock_seconds": snap["wall_clock_seconds"],
                "unique_citations": snap["unique_citations"],
                "evaluation": snap_eval,
            }

        base_record = evaluated_cache[source_iter]
        iter_evals[str(iter_k)] = {
            **base_record,
            "iteration": iter_k,
            "carried_forward": carried,
        }

    return iter_evals


async def _run_agent_benchmark_async(
    targets: list[AgentTargetConfig],
    dataset_items: list[dict[str, Any]],
    max_iterations: int,
    use_ragas: bool,
    judge_provider: str | None,
    judge_model: str | None,
    skip_section_ragas: bool = False,
    reference_free: bool = False,
    checkpoint_file: Path | None = None,
    checkpoint_iterations: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    harness = DeepSearchAgentHarness(max_iterations=max_iterations, retain_collection=False)
    is_mock_only = all(t.provider == "mock" for t in targets)
    evaluator = RagasEvaluator(
        judge_provider=judge_provider,
        judge_model=judge_model,
        force_mock=(not use_ragas) or is_mock_only,
    )
    if not evaluator.force_mock:
        active_judge = await evaluator.apreflight_judge()
        console.print(f"Active Judge: [green]{active_judge}[/green]")

    completed_map = _load_agent_checkpoint(checkpoint_file) if checkpoint_file else {}
    if completed_map:
        console.print(f"Resuming from checkpoint: [yellow]{len(completed_map)}[/yellow] completed run(s) loaded")

    runs: list[dict[str, Any]] = []
    total = len(targets) * len(dataset_items)
    step = 0

    for target in targets:
        for item in dataset_items:
            step += 1
            topic_id = str(item.get("id", ""))
            cache_key = (target.label, topic_id)
            if cache_key in completed_map:
                console.print(
                    f"[{step}/{total}] Skipping [bold]{target.label}[/bold] on [cyan]{topic_id}[/cyan] (cached in checkpoint)"
                )
                runs.append(completed_map[cache_key])
                continue

            console.print(
                f"[{step}/{total}] Running [bold]{target.label}[/bold] on [cyan]{topic_id}[/cyan]: {item['topic'][:60]}..."
            )
            run_data = (
                await harness.run_topic(target, item, checkpoint_iterations=checkpoint_iterations)
                if checkpoint_iterations
                else await harness.run_topic(target, item)
            )
            evaluation = await evaluator.aevaluate_report(
                topic=run_data["topic"],
                report=run_data["final_report"],
                retrieved_contexts=run_data["retrieved_contexts"],
                reference=None if reference_free else run_data.get("reference"),
                ground_truth_sources=run_data["evidence_chunks"],
                citation_map=run_data["citation_map"],
                section_records=None if skip_section_ragas else run_data["section_records"],
                run_ragas=use_ragas and target.provider != "mock",
            )
            run_data["evaluation"] = evaluation
            if checkpoint_iterations:
                run_data["iteration_evaluations"] = await _evaluate_iteration_checkpoints(
                    evaluator=evaluator,
                    run_data=run_data,
                    checkpoint_iterations=checkpoint_iterations,
                    use_ragas=use_ragas,
                    target=target,
                    skip_section_ragas=skip_section_ragas,
                    reference_free=reference_free,
                )
            runs.append(run_data)
            if checkpoint_file is not None:
                checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_file.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(run_data, default=str) + "\n")
                    cf.flush()

    return runs


def _parse_checkpoint_iters(raw: str | None) -> tuple[int, ...] | None:
    """Parse comma-separated iteration checkpoint numbers (e.g., '0,1,3,5')."""
    if not raw or not raw.strip():
        return None
    parsed = tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))
    return parsed or None


def run_agent_benchmarks(
    targets: list[str] | None = None,
    dataset_path: str = "./eval/test_dataset.json",
    limit: int | None = None,
    max_iterations: int = 2,
    use_ragas: bool = True,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    skip_section_ragas: bool = False,
    reference_free: bool = False,
    resume_from: str | None = None,
    output_dir: str = "./eval/results",
    checkpoint_iterations: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end LangGraph agent benchmarking scored with Ragas."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_file = Path(resume_from) if resume_from else (out_path / f"agent_ragas_checkpoint_{ts}.jsonl")

    target_specs = targets or [
        "base:ollama:qwen2.5:3b",
        "finetuned:ollama:deepsearch-3b:latest",
    ]
    parsed_targets = [parse_target_spec(spec) for spec in target_specs]
    items = load_agent_dataset(dataset_path=dataset_path, limit=limit)

    console.print("\n[bold cyan]DeepSearch-Local: Section 4.x Ragas Agent Harness Benchmark[/bold cyan]")
    console.print(f"Targets:      {[t.label for t in parsed_targets]}")
    console.print(f"Dataset:      [blue]{dataset_path}[/blue] ({len(items)} topics)")
    console.print(f"Max Loops:    {max_iterations}")
    console.print(f"Ragas Judge:  {'Enabled' if use_ragas else 'Mock/Deterministic only'}")
    console.print(
        f"Eval Scope:   {'Reference-free only' if reference_free else 'Auto (uses dataset reference if present)'}"
    )
    console.print(f"Checkpoint:   [blue]{checkpoint_file}[/blue]\n")

    runs = asyncio.run(
        _run_agent_benchmark_async(
            targets=parsed_targets,
            dataset_items=items,
            max_iterations=max_iterations,
            use_ragas=use_ragas,
            judge_provider=judge_provider,
            judge_model=judge_model,
            skip_section_ragas=skip_section_ragas,
            reference_free=reference_free,
            checkpoint_file=checkpoint_file,
            checkpoint_iterations=checkpoint_iterations,
        )
    )

    summary = aggregate_agent_results(runs)
    print_agent_summary(summary)

    json_path = out_path / f"agent_ragas_results_{ts}.json"
    md_path = out_path / f"agent_ragas_report_{ts}.md"

    # Persist concise run records (strip huge raw chunk duplicates if needed while keeping report & evals)
    json_path.write_text(
        json.dumps({"summary": summary, "runs": runs}, indent=2, default=str),
        encoding="utf-8",
    )
    markdown_report = generate_agent_markdown_report(summary, runs)
    md_path.write_text(markdown_report, encoding="utf-8")

    try:
        (out_path / "latest_agent_ragas.md").write_text(markdown_report, encoding="utf-8")
        (out_path / "latest_agent_ragas.json").write_text(
            json_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
    except OSError as exc:
        logger.debug("Could not update latest agent Ragas outputs: %s", exc)

    console.print("\n[bold green]Agent Ragas Benchmark Complete![/bold green]")
    console.print(f"JSON saved to: [blue]{json_path}[/blue]")
    console.print(f"Markdown saved to: [blue]{md_path}[/blue]")

    return {"summary": summary, "runs": runs, "json_path": str(json_path), "md_path": str(md_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSearch-Local Comparative Benchmark Runner")
    parser.add_argument(
        "--mode",
        choices=["tasks", "agent"],
        default="tasks",
        help="Benchmark mode: single-turn 'tasks' or end-to-end 'agent' (Ragas)",
    )
    # Single-turn task mode flags
    parser.add_argument("--backend", choices=["hf", "ollama", "mock"], default="hf", help="Inference backend (tasks mode)")
    parser.add_argument("--base_model", type=str, default=None, help="Base model identifier or path (tasks mode)")
    parser.add_argument("--ft_model", type=str, default=None, help="Fine-tuned model/adapter path (tasks mode)")
    parser.add_argument("--dataset_path", type=str, default=None, help="Dataset path (JSONL for tasks, JSON for agent)")
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated tasks to evaluate (tasks mode)")
    parser.add_argument("--limit", type=int, default=None, help="Max test items per task or max topics")
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM judge in tasks mode")
    # Agent Ragas mode flags
    parser.add_argument(
        "--targets",
        type=str,
        default="base:ollama:qwen2.5:3b,finetuned:ollama:deepsearch-3b:latest",
        help="Comma-separated targets like 'base:ollama:qwen2.5:3b,finetuned:ollama:deepsearch-3b:latest' or 'mock'",
    )
    parser.add_argument("--max-iterations", type=int, default=2, help="Max LangGraph reflection loops (agent mode)")
    parser.add_argument("--judge-provider", type=str, default=None, help="Preferred Ragas judge provider (rwth-gpt|gemini|openrouter)")
    parser.add_argument("--judge-model", type=str, default=None, help="Preferred Ragas judge model name")
    parser.add_argument("--no-ragas", action="store_true", help="Use deterministic/mock scoring instead of cloud Ragas judge")
    parser.add_argument("--skip-section-ragas", action="store_true", help="Skip per-section Ragas calls to reduce judge RPM")
    parser.add_argument(
        "--reference-free",
        action="store_true",
        help="Run only reference-free Ragas metrics even if dataset items contain 'reference'",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to a prior agent_ragas_checkpoint_*.jsonl file to resume an interrupted run",
    )
    parser.add_argument(
        "--checkpoint-iters",
        type=str,
        default=None,
        help="Comma-separated synthesis iterations to snapshot and score (e.g. '0,1,3,5')",
    )
    parser.add_argument("--output_dir", type=str, default="./eval/results", help="Directory for output reports")

    args = parser.parse_args()

    if args.mode == "agent":
        target_list = [t.strip() for t in args.targets.split(",") if t.strip()]
        run_agent_benchmarks(
            targets=target_list,
            dataset_path=args.dataset_path or "./eval/test_dataset.json",
            limit=args.limit,
            max_iterations=args.max_iterations,
            use_ragas=not args.no_ragas,
            judge_provider=args.judge_provider,
            judge_model=args.judge_model,
            skip_section_ragas=args.skip_section_ragas,
            reference_free=args.reference_free,
            resume_from=args.resume_from,
            output_dir=args.output_dir,
            checkpoint_iterations=_parse_checkpoint_iters(args.checkpoint_iters),
        )
        return

    tasks_list = [t.strip() for t in args.tasks.split(",")] if args.tasks else ["all"]
    run_benchmarks(
        backend=args.backend,
        base_model_name=args.base_model,
        ft_model_name=args.ft_model,
        dataset_path=args.dataset_path or "./eval/test_dataset_tasks.jsonl",
        tasks=tasks_list,
        limit=args.limit,
        use_judge=not args.no_judge,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
