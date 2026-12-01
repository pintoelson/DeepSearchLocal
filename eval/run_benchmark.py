"""Comparative evaluation runner for DeepSearch-Local.

Supports two evaluation modes:
1. `--mode tasks` (default): Single-turn capability benchmark comparing Base vs Fine-Tuned SLM
   across Tool Calling, Grounded Synthesis, Query Decomposition, and Gap Reflection.
2. `--mode agent`: Full Section 4.x end-to-end LangGraph agent harness benchmark using
   native Ragas metrics (Faithfulness, Answer Relevancy, Context Precision, Context Recall,
   Context Entity Recall, Factual Correctness, Domain Rubrics) alongside deterministic
   citation precision, outline coverage, latency, and cost metrics.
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
        "outline_coverage",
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
        summary["targets"][target_label] = agg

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


def print_agent_summary(summary: dict[str, Any]) -> None:
    """Print comparative Ragas + Agent scorecard table to terminal."""
    include_ref = _has_reference_metrics(summary)
    table = Table(title="DeepSearch-Local Section 4.x Ragas Agent Benchmark", header_style="bold cyan")
    table.add_column("Target Model", style="bold")
    table.add_column("Topics", justify="center")
    table.add_column("Faithfulness", justify="right")
    table.add_column("Ans. Rel.", justify="right")
    table.add_column("Ctx Prec.", justify="right")
    if include_ref:
        table.add_column("Ctx Recall", justify="right")
        table.add_column("Entity Rec.", justify="right")
    table.add_column("Rubric", justify="right")
    table.add_column("Cit. Prec.", justify="right")
    table.add_column("Outline Cov.", justify="right")
    table.add_column("Composite", justify="right")
    table.add_column("Avg Time (s)", justify="right")

    for target_label, data in summary.get("targets", {}).items():
        m = data["metrics"]
        row = [
            target_label,
            str(data["topics_evaluated"]),
            _fmt(m.get("faithfulness")),
            _fmt(m.get("answer_relevancy")),
            _fmt(m.get("context_precision")),
        ]
        if include_ref:
            row.extend([
                _fmt(m.get("context_recall")),
                _fmt(m.get("context_entity_recall")),
            ])
        row.extend([
            _fmt(m.get("aspect_critique_score")),
            _fmt(m.get("citation_precision")),
            _fmt(m.get("outline_coverage")),
            _fmt(m.get("composite_score")),
            f"{data['avg_wall_clock_seconds']:.1f}",
        ])
        table.add_row(*row)
    console.print(table)


def generate_agent_markdown_report(summary: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    """Generate Markdown report summarizing Ragas + deterministic agent evaluation results."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    include_ref = _has_reference_metrics(summary)

    headers = [
        "Target Model",
        "Topics",
        "Faithfulness",
        "Answer Relevancy",
        "Context Precision",
    ]
    if include_ref:
        headers.extend(["Context Recall", "Entity Recall"])
    headers.extend([
        "Rubric",
        "Citation Precision",
        "Outline Coverage",
        "Composite",
        "Avg Time (s)",
    ])
    aligns = [":---"] + [":---:"] * (len(headers) - 1)

    lines = [
        "# DeepSearch-Local: Ragas Agent Benchmark Report",
        f"**Date:** {now_str}  ",
        f"**Total Evaluated Runs:** {summary.get('total_runs', 0)}\n",
        "## 1. Report-Level Ragas & Deterministic Scorecard\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for target_label, data in summary.get("targets", {}).items():
        m = data["metrics"]
        cells = [
            f"**{target_label}**",
            str(data["topics_evaluated"]),
            _fmt(m.get("faithfulness")),
            _fmt(m.get("answer_relevancy")),
            _fmt(m.get("context_precision")),
        ]
        if include_ref:
            cells.extend([
                _fmt(m.get("context_recall")),
                _fmt(m.get("context_entity_recall")),
            ])
        cells.extend([
            _fmt(m.get("aspect_critique_score")),
            _fmt(m.get("citation_precision")),
            _fmt(m.get("outline_coverage")),
            f"**{_fmt(m.get('composite_score'))}**",
            f"{data['avg_wall_clock_seconds']:.1f}",
        ])
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 2. Section-Level Ragas Averages\n",
        "| Target Model | Section Faithfulness | Section Answer Relevancy | Section Context Precision |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for target_label, data in summary.get("targets", {}).items():
        sm = data.get("section_metrics", {})
        lines.append(
            f"| **{target_label}** | {_fmt(sm.get('section_faithfulness'))} | "
            f"{_fmt(sm.get('section_answer_relevancy'))} | {_fmt(sm.get('section_context_precision'))} |"
        )

    lines.append("\n## 3. Per-Topic Run Details\n")
    for idx, r in enumerate(runs, start=1):
        ev = r["evaluation"]
        score_parts = [
            f"Faithfulness={_fmt(ev.get('faithfulness'))}",
            f"AnswerRelevancy={_fmt(ev.get('answer_relevancy'))}",
            f"ContextPrecision={_fmt(ev.get('context_precision'))}",
            f"Rubric={_fmt(ev.get('aspect_critique_score'))}",
        ]
        if ev.get("context_recall") is not None:
            score_parts.append(f"ContextRecall={_fmt(ev.get('context_recall'))}")
        if ev.get("context_entity_recall") is not None:
            score_parts.append(f"EntityRecall={_fmt(ev.get('context_entity_recall'))}")
        score_parts.append(f"Composite={_fmt(ev.get('composite_score'))}")

        lines.extend([
            f"### {idx}. [{r['topic_id']}] {r['topic']} — *{r['target_label']}*",
            f"- **Judge:** `{ev.get('judge_model')}` (`{ev.get('mode')}`) | **Wall Clock:** {r['wall_clock_seconds']}s | **Iterations:** {r['iterations']} | **Citations:** {r['unique_citations']}",
            f"- **Scores:** {', '.join(score_parts)}",
            "",
        ])

    return "\n".join(lines)


async def _run_agent_benchmark_async(
    targets: list[AgentTargetConfig],
    dataset_items: list[dict[str, Any]],
    max_iterations: int,
    use_ragas: bool,
    judge_provider: str | None,
    judge_model: str | None,
    skip_section_ragas: bool = False,
    reference_free: bool = False,
) -> list[dict[str, Any]]:
    harness = DeepSearchAgentHarness(max_iterations=max_iterations, retain_collection=False)
    is_mock_only = all(t.provider == "mock" for t in targets)
    evaluator = RagasEvaluator(
        judge_provider=judge_provider,
        judge_model=judge_model,
        force_mock=(not use_ragas) or is_mock_only,
    )

    runs: list[dict[str, Any]] = []
    total = len(targets) * len(dataset_items)
    step = 0

    for target in targets:
        for item in dataset_items:
            step += 1
            console.print(
                f"[{step}/{total}] Running [bold]{target.label}[/bold] on [cyan]{item.get('id')}[/cyan]: {item['topic'][:60]}..."
            )
            run_data = await harness.run_topic(target, item)
            evaluation = await evaluator.aevaluate_report(
                topic=run_data["topic"],
                report=run_data["final_report"],
                retrieved_contexts=run_data["retrieved_contexts"],
                reference=None if reference_free else run_data.get("reference"),
                expected_outline_topics=run_data.get("expected_key_aspects"),
                ground_truth_sources=run_data["evidence_chunks"],
                citation_map=run_data["citation_map"],
                section_records=None if skip_section_ragas else run_data["section_records"],
                run_ragas=use_ragas and target.provider != "mock",
            )
            run_data["evaluation"] = evaluation
            runs.append(run_data)

    return runs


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
    output_dir: str = "./eval/results",
) -> dict[str, Any]:
    """Execute end-to-end LangGraph agent benchmarking scored with Ragas."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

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
        f"Eval Scope:   {'Reference-free only' if reference_free else 'Auto (uses dataset reference if present)'}\n"
    )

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
        )
    )

    summary = aggregate_agent_results(runs)
    print_agent_summary(summary)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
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
            output_dir=args.output_dir,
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
