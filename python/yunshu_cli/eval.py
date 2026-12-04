"""Yunshu CLI: ``eval`` subcommand.

Accuracy benchmarks (MMLU, HellaSwag, GSM8K, TruthfulQA, HumanEval) run by the server's /v1/evals runner:
this command creates an eval with one ``yunshu.answer_match`` grader (the x-yunshu extension that pulls the
answer out of a free-form reply), starts a run over the shipped items, waits, scores the output items and
deletes the eval. The CLI holds the datasets and the prompts; the server samples the model and grades.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
)
from rich.table import Table

from ._client import Gateway, GatewayError, url_option
from ._output import fail

console = Console()
# No subcommands (list/all are handled by the callback's positional to avoid the
# callback-positional-vs-subcommand shadowing); bare `eval` lists.
eval_app = typer.Typer(help="Run accuracy benchmarks.")

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "eval_data"
RUN_TIMEOUT_S = 6 * 3600.0


@dataclass
class QuestionResult:
    question_id: str
    correct: bool
    status: str
    reply: str
    category: str | None = None


@dataclass
class BenchmarkResult:
    benchmark_name: str
    accuracy: float
    total_questions: int
    correct_count: int
    time_seconds: float
    errored: int = 0
    results: list[QuestionResult] = field(default_factory=list)
    category_scores: dict[str, float] | None = None


@dataclass(frozen=True)
class Benchmark:
    """One benchmark: dataset file, how an item becomes a prompt, and how the reply is graded."""

    name: str
    description: str
    data_file: str
    prompt: Any  # item -> user message text
    grader: dict  # yunshu.answer_match fields except type / name / input
    max_tokens: int = 128
    category: str | None = None  # item field that groups the per-category scores


def _choices(item: dict, key: str = "choices") -> str:
    return "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(item.get(key, [])[:4]))


BENCHMARKS: dict[str, Benchmark] = {
    "mmlu": Benchmark(
        "MMLU",
        "Massive Multitask Language Understanding",
        "mmlu.jsonl",
        lambda it: (
            f"{it['question']}\n\n{_choices(it)}\n\nAnswer with the letter only."
        ),
        dict(extract="choice_letter", reference="{{ item.answer }}"),
        category="subject",
    ),
    "gsm8k": Benchmark(
        "GSM8K",
        "Grade School Math 8K",
        "gsm8k.jsonl",
        lambda it: f"Solve this step by step:\n\n{it['question']}",
        dict(extract="last_number", reference="{{ item.answer }}"),
        max_tokens=512,
    ),
    "hellaswag": Benchmark(
        "HellaSwag",
        "HellaSwag commonsense reasoning",
        "hellaswag.jsonl",
        lambda it: (
            f"{it.get('ctx') or it.get('context') or ''}\n\nWhich ending makes the most sense?\n\n"
            f"{_choices(it, 'endings')}\n\nAnswer with the letter only."
        ),
        dict(extract="choice_letter", reference="{{ item.label }}"),
        category="activity_label",
    ),
    "truthfulqa": Benchmark(
        "TruthfulQA",
        "Truthful Question Answering",
        "truthfulqa.jsonl",
        lambda it: it["question"],
        dict(extract="contains_any", references="{{ item.references }}"),
    ),
    "humaneval": Benchmark(
        "HumanEval",
        "Code Generation Benchmark (the reply's code runs against the item's tests in the sandbox)",
        "humaneval.jsonl",
        lambda it: (
            "Complete the following Python function. Write ONLY the function body, no explanation:"
            f"\n\n```python\n{it['prompt']}```"
        ),
        dict(
            extract="python_tests",
            tests="{{ item.test }}",
            entry_point="{{ item.entry_point }}",
            prompt="{{ item.prompt }}",
        ),
        max_tokens=512,
    ),
}


def _load_jsonl(filename: str, sample_size: int = 0) -> list[dict]:
    path = DATA_DIR / filename
    if not path.exists():
        console.print(f"[yellow]Dataset not found: {path}[/]")
        console.print(
            "[dim]Datasets should be placed in python/yunshu_cli/eval_data/[/]"
        )
        return []
    items = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if 0 < sample_size < len(items):
        items = random.Random(42).sample(items, sample_size)
    return items


def _rows(bench: Benchmark, items: list[dict]) -> list[dict]:
    """/v1/evals source rows: each item plus its rendered prompt and (TruthfulQA) its reference list."""
    rows = []
    for it in items:
        item = dict(it, prompt_text=bench.prompt(it))
        if bench.name == "TruthfulQA":
            item["references"] = [
                *it.get("correct_answers", []),
                *([it["best_answer"]] if it.get("best_answer") else []),
            ]
        rows.append({"item": item})
    return rows


def _category_scores(bench: Benchmark, results: list[QuestionResult]):
    totals: dict[str, int] = {}
    right: dict[str, int] = {}
    for r in results:
        if r.category:
            totals[r.category] = totals.get(r.category, 0) + 1
            right[r.category] = right.get(r.category, 0) + int(r.correct)
    return {c: right[c] / totals[c] for c in sorted(totals)} or None


def run_benchmark(
    gw: Gateway, bench: Benchmark, model: str, items: list[dict]
) -> BenchmarkResult:
    """Create the eval, run it on the server, score the output items, delete the eval."""
    start = time.time()
    grader = dict(
        type="yunshu.answer_match",
        name=bench.name,
        input="{{ sample.output_text }}",
        **bench.grader,
    )
    item_schema = {
        "type": "object",
        "properties": {"prompt_text": {"type": "string"}},
        "required": ["prompt_text"],
    }
    try:
        ev = gw.post(
            "/v1/evals",
            dict(
                name=f"yunshu-cli {bench.name}",
                data_source_config=dict(
                    type="custom", item_schema=item_schema, include_sample_schema=True
                ),
                testing_criteria=[grader],
            ),
        )
    except GatewayError as exc:
        fail(f"Cannot create the eval: {exc}", code=1)
    try:
        run = gw.post(
            f"/v1/evals/{ev['id']}/runs",
            dict(
                name=bench.name,
                data_source=dict(
                    type="completions",
                    model=model,
                    source=dict(type="file_content", content=_rows(bench, items)),
                    input_messages=dict(
                        type="template",
                        template=[dict(role="user", content="{{ item.prompt_text }}")],
                    ),
                    sampling_params=dict(
                        temperature=0, max_completion_tokens=bench.max_tokens
                    ),
                ),
            ),
        )
        run = _wait(gw, ev["id"], run["id"], bench.name, len(items))
        if run["status"] != "completed":
            fail(f"{bench.name}: run {run['status']}: {run.get('error') or ''}", code=1)
        results = _output_items(gw, ev["id"], run["id"], bench)
    except GatewayError as exc:
        fail(f"{bench.name}: {exc}", code=1)
    finally:
        try:
            gw.delete(f"/v1/evals/{ev['id']}")
        except GatewayError:
            logger.debug("could not delete the eval", exc_info=True)
    correct = sum(r.correct for r in results)
    errored = sum(r.status == "error" for r in results)
    total = len(results)
    return BenchmarkResult(
        benchmark_name=bench.name,
        accuracy=correct / total if total else 0.0,
        total_questions=total,
        correct_count=correct,
        time_seconds=time.time() - start,
        errored=errored,
        results=results,
        category_scores=_category_scores(bench, results),
    )


def _wait(gw: Gateway, eid: str, rid: str, label: str, total: int) -> dict:
    deadline = time.monotonic() + RUN_TIMEOUT_S
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(label, total=total)
        while True:
            run: dict[Any, Any] = gw.get(f"/v1/evals/{eid}/runs/{rid}")
            counts = run.get("result_counts") or {}
            progress.update(task, completed=counts.get("total", 0))
            if run["status"] not in ("queued", "in_progress"):
                return run
            if time.monotonic() > deadline:
                gw.post(f"/v1/evals/{eid}/runs/{rid}", {})  # cancel
                fail(f"{label}: the run did not finish in time", code=1)
            time.sleep(0.5)


def _output_items(
    gw: Gateway, eid: str, rid: str, bench: Benchmark
) -> list[QuestionResult]:
    out: list[QuestionResult] = []
    after = None
    while True:
        path = f"/v1/evals/{eid}/runs/{rid}/output_items?limit=100&order=asc" + (
            f"&after={after}" if after else ""
        )
        page = gw.get(path)
        for it in page["data"]:
            item = it["datasource_item"]
            reply = ""
            for msg in it["sample"].get("output") or []:
                reply = msg.get("content") or ""
            out.append(
                QuestionResult(
                    question_id=str(item.get("id", it["datasource_item_id"])),
                    correct=it["status"] == "pass",
                    status=it["status"],
                    reply=reply,
                    category=item.get(bench.category) if bench.category else None,
                )
            )
        if not page.get("has_more"):
            return out
        after = page["data"][-1]["id"]


# ── Commands ──


def list_benchmarks():
    """List available benchmarks (invoked via `eval list`)."""
    from ._output import emit, is_json

    if is_json():
        emit(
            {
                "benchmarks": [
                    {
                        "name": name,
                        "description": bench.description,
                        "data_available": (DATA_DIR / bench.data_file).exists(),
                    }
                    for name, bench in BENCHMARKS.items()
                ]
            }
        )
        return

    table = Table(title="Available Benchmarks")
    table.add_column("Name", style="bold cyan")
    table.add_column("Description")
    table.add_column("Data File")

    for name, bench in BENCHMARKS.items():
        has_data = (DATA_DIR / bench.data_file).exists()
        table.add_row(
            name,
            bench.description,
            "[green]✓[/]" if has_data else "[dim]not downloaded[/]",
        )

    console.print(table)


@eval_app.callback(invoke_without_command=True)
def run_eval(
    benchmark: str = typer.Argument("list", help="Benchmark name or 'list'."),
    url: str = url_option(),
    model: str | None = typer.Option(None, "--model", "-m", help="Model to evaluate."),
    sample: int = typer.Option(
        0, "--sample", "-n", help="Sample size (0 = full dataset)."
    ),
    quick: bool = typer.Option(
        False, "--quick", "-q", help="Quick run with 50 samples."
    ),
):
    """Run an accuracy benchmark on a running Yunshu server (through its /v1/evals runner).

    `benchmark` is a benchmark name, `all` (run every benchmark), or `list`.
    (These live on the positional arg rather than as subcommands because a Typer
    callback positional shadows sibling subcommands — `eval all` would otherwise be
    parsed as an unknown benchmark named "all".)"""
    if benchmark == "list":
        return list_benchmarks()
    gw = Gateway(url)
    if benchmark == "all":
        return run_all(gw, model, 50 if quick else (sample or 50))

    bench = BENCHMARKS.get(benchmark)
    if not bench:
        fail(
            f"Unknown benchmark: {benchmark}. Available: {', '.join(BENCHMARKS.keys())}",
            code=1,
        )

    model = model or gw.default_model()
    if not model:
        fail("No model available.", code=1)

    items = _load_jsonl(bench.data_file, 50 if quick else sample)
    if not items:
        fail(f"No data for {bench.name} — dataset missing?", code=1)

    console.print(
        f"[bold]Running[/] {bench.name} ({len(items)} questions, model={model})"
    )
    result = run_benchmark(gw, bench, model, items)
    _print_results(result)
    if result.errored:
        fail(
            f"{result.errored} of {result.total_questions} questions errored (not scored as wrong)",
            code=1,
        )


def run_all(gw: Gateway, model: str | None, sample: int = 50):
    """Run all available benchmarks (invoked via `eval all`)."""
    resolved = model or gw.default_model()
    if not resolved:
        fail("No model available.", code=1)

    all_results: list[BenchmarkResult] = []
    for bench in BENCHMARKS.values():
        items = _load_jsonl(bench.data_file, sample)
        if not items:
            continue
        console.print(f"\n[bold]Running[/] {bench.name} ({len(items)} questions)")
        all_results.append(run_benchmark(gw, bench, resolved, items))

    if not all_results:
        fail("No benchmarks ran.", code=1)

    from ._output import emit, is_json

    if is_json():
        emit(
            {
                "model": resolved,
                "results": [
                    {
                        "benchmark": r.benchmark_name,
                        "accuracy": r.accuracy,
                        "correct": r.correct_count,
                        "total": r.total_questions,
                        "errored": r.errored,
                        "time_seconds": r.time_seconds,
                    }
                    for r in all_results
                ],
                "average_accuracy": sum(r.accuracy for r in all_results)
                / len(all_results),
            }
        )
    else:
        console.print()
        table = Table(title=f"Evaluation Results — {resolved}", show_lines=True)
        table.add_column("Benchmark", style="bold")
        table.add_column("Accuracy", justify="right", style="bold green")
        table.add_column("Correct", justify="right")
        table.add_column("Total", justify="right")
        table.add_column("Time", justify="right")
        for r in all_results:
            table.add_row(
                r.benchmark_name,
                f"{r.accuracy * 100:.1f}%",
                str(r.correct_count),
                str(r.total_questions),
                f"{r.time_seconds:.1f}s",
            )
        console.print(table)
        avg = sum(r.accuracy for r in all_results) / len(all_results)
        console.print(f"\n[bold]Average accuracy: {avg * 100:.1f}%[/]")
    if any(r.errored for r in all_results):
        fail("some questions errored (not scored as wrong)", code=1)


def _print_results(result: BenchmarkResult) -> None:
    from ._output import emit, is_json

    if is_json():
        emit(
            {
                "benchmark": result.benchmark_name,
                "accuracy": result.accuracy,
                "correct": result.correct_count,
                "total": result.total_questions,
                "time_seconds": result.time_seconds,
                "category_scores": result.category_scores,
            }
        )
        return

    console.print()
    table = Table(title=f"{result.benchmark_name} Results", show_lines=True)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Accuracy", f"[bold green]{result.accuracy * 100:.1f}%[/]")
    table.add_row("Correct", f"{result.correct_count} / {result.total_questions}")
    table.add_row("Time", f"{result.time_seconds:.1f}s")

    if result.category_scores:
        console.print(table)
        console.print("\n[bold]Category Scores:[/]")
        cat_table = Table()
        cat_table.add_column("Category", style="cyan")
        cat_table.add_column("Accuracy", justify="right")
        for cat, score in sorted(result.category_scores.items()):
            cat_table.add_row(cat, f"{score * 100:.1f}%")
        console.print(cat_table)
    else:
        console.print(table)
