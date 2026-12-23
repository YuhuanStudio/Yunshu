"""Yunshu CLI — bench subcommand.

Run performance benchmarks: roofline, latency, throughput, memory.
"""

from __future__ import annotations

import logging
import time
import uuid

logger = logging.getLogger(__name__)

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from yunshu_engine.settings import mask_url_userinfo

from ._client import http_kwargs, unreachable
from ._output import auth_headers, fail

console = Console()


def _fresh_prompt(words: int) -> str:
    """About ``words`` tokens whose first ones no earlier request had, so the server's prefix
    cache cannot answer for the prompt: a benchmark measures the prefill too."""
    return f"{uuid.uuid4().hex} " + "hello " * words


def _named(url: str, model: str | None) -> str:
    """``model``, else the chat model the server has loaded or lists."""
    from ._client import Gateway, check_url

    check_url(url)
    found = model or Gateway(url).default_model()
    if not found:
        fail(
            "No model to benchmark: name one with --model (is the server running?).",
            code=1,
        )
    return found


bench_app = typer.Typer(help="Run benchmarks.", no_args_is_help=True)


@bench_app.command("roofline")
def bench_roofline(
    min_size: int = typer.Option(64, "--min", help="Min matrix dimension."),
    max_size: int = typer.Option(8192, "--max", help="Max matrix dimension."),
    dtype: str = typer.Option(
        "float16", "--dtype", help="Data type (float16, bfloat16, float32)."
    ),
    steps: int = typer.Option(8, "--steps", help="Number of size steps."),
):
    """Apple GPU roofline benchmark — measure GEMM throughput vs matrix size."""
    import mlx.core as mx
    import numpy as np

    dtype_map = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}
    mx_dtype = dtype_map.get(dtype)
    if mx_dtype is None:
        fail(f"Unknown dtype: {dtype}", code=1)

    console.print(f"[bold]Roofline Benchmark[/] dtype={dtype}")

    sizes = np.logspace(
        np.log10(min_size), np.log10(max_size), steps, dtype=int
    ).tolist()

    results = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("GEMM roofline", total=None)
        for size in sizes:
            progress.update(task, description=f"M×K×N = {size}×{size}×{size}")

            # Warmup
            a = mx.random.normal((size, size), dtype=mx_dtype)
            b = mx.random.normal((size, size), dtype=mx_dtype)
            mx.eval(a, b, a @ b)
            mx.synchronize()

            # Benchmark
            num_iters = max(1, min(100, 2**20 // (size * size)))
            t0 = time.perf_counter()
            outs = [a @ b for _ in range(num_iters)]
            mx.eval(outs)
            mx.synchronize()
            elapsed = time.perf_counter() - t0

            # Compute FLOPs: 2*M*K*N for matmul
            flops = 2.0 * size * size * size * num_iters
            tflops = flops / elapsed / 1e12

            results.append(
                {
                    "size": size,
                    "flops_per_s": tflops,
                    "time_ms": elapsed / num_iters * 1000,
                }
            )

    from ._output import emit, is_json

    if is_json():
        emit(
            {
                "dtype": str(dtype),
                "peak_tflops": max(r["flops_per_s"] for r in results),
                "results": results,
            }
        )
        return

    # Display results
    table = Table(title="GEMM Roofline", show_lines=True)
    table.add_column("M=K=N", justify="right")
    table.add_column("TFLOPS", justify="right", style="bold green")
    table.add_column("Time (ms)", justify="right")

    peak = max(r["flops_per_s"] for r in results)
    for r in results:
        bar_len = int(r["flops_per_s"] / peak * 20)
        bar = "█" * bar_len
        table.add_row(
            str(r["size"]),
            f"{r['flops_per_s']:.2f} {bar}",
            f"{r['time_ms']:.3f}",
        )

    console.print(table)
    console.print(f"\n[dim]Peak: {peak:.2f} TFLOPS ({dtype})[/]")


@bench_app.command("latency")
def bench_latency(
    url: str = typer.Option(
        "http://localhost:8000",
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Server URL.",
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Model name."),
    prompt_tokens: int = typer.Option(32, "--prompt", help="Prompt length."),
    max_tokens: int = typer.Option(64, "--max-tokens", help="Max output tokens."),
    num_requests: int = typer.Option(
        10, "--requests", "-n", min=1, help="Number of requests."
    ),
):
    """Benchmark inference latency against a running server."""

    import httpx

    model = _named(url, model)
    latencies = []
    # one unmeasured request first: it loads the model and builds its kernels
    try:
        httpx.post(
            f"{url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": _fresh_prompt(prompt_tokens)}],
                "max_tokens": 1,
            },
            headers=auth_headers(url),
            timeout=600,
            **http_kwargs(url),
        )
    except httpx.ConnectError:
        unreachable(url)
    except httpx.HTTPError:
        logger.debug("warm-up request failed", exc_info=True)

    console.print(
        f"[bold]Latency Benchmark[/] — {num_requests} requests to {mask_url_userinfo(url)}"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Sending requests...", total=num_requests)

        for i in range(num_requests):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": _fresh_prompt(prompt_tokens)}],
                "max_tokens": max_tokens,
                "stream": False,
            }

            t0 = time.perf_counter()
            try:
                resp = httpx.post(
                    f"{url}/v1/chat/completions",
                    json=payload,
                    headers=auth_headers(url),
                    timeout=120,
                    **http_kwargs(url),
                )
                elapsed = time.perf_counter() - t0

                if resp.status_code == 200:
                    data = resp.json()
                    usage = data.get("usage", {})
                    comp_tokens = usage.get("completion_tokens", max_tokens)
                    latency_per_tok = elapsed / comp_tokens if comp_tokens > 0 else 0
                    latencies.append(
                        {
                            "total": elapsed,
                            "per_token": latency_per_tok,
                            "completion_tokens": comp_tokens,
                        }
                    )
                else:
                    console.print(
                        f"  [red]Request {i + 1} failed: {resp.status_code}[/]"
                    )
            except httpx.ConnectError:
                # ten identical "connection refused" lines say nothing more than one
                unreachable(url)
            except Exception as e:
                logger.debug(
                    "Latency benchmark request %d failed", i + 1, exc_info=True
                )
                console.print(f"  [red]Request {i + 1} error: {e}[/]")

            progress.update(task, advance=1)

    if not latencies:
        fail("No successful requests.", code=1)

    totals = [l["total"] for l in latencies]
    per_tok = [l["per_token"] for l in latencies]

    def _pct(data):
        arr = sorted(data)
        return {
            "p50": arr[len(arr) // 2],
            "p95": arr[int(len(arr) * 0.95)],
            "p99": arr[min(int(len(arr) * 0.99), len(arr) - 1)],
        }

    from ._output import emit, is_json

    if is_json():
        emit(
            {
                "requests": len(latencies),
                "total_latency_s": _pct(totals),
                "per_token_ms": _pct([d * 1000 for d in per_tok]),
            }
        )
        return

    table = Table(title="Latency Results")
    table.add_column("Metric", style="bold")
    table.add_column("P50", justify="right")
    table.add_column("P95", justify="right")
    table.add_column("P99", justify="right")

    for label, data in [
        ("Total Latency (s)", totals),
        ("Per-token (ms)", [d * 1000 for d in per_tok]),
    ]:
        arr = sorted(data)
        p50 = arr[len(arr) // 2]
        p95 = arr[int(len(arr) * 0.95)]
        p99 = arr[min(int(len(arr) * 0.99), len(arr) - 1)]
        table.add_row(label, f"{p50:.3f}", f"{p95:.3f}", f"{p99:.3f}")

    console.print(table)


@bench_app.command("throughput")
def bench_throughput(
    url: str = typer.Option(
        "http://localhost:8000",
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Server URL.",
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Model name."),
    concurrency: int = typer.Option(
        4, "--concurrency", "-c", help="Concurrent requests."
    ),
    num_requests: int = typer.Option(20, "--requests", "-n", help="Total requests."),
    max_tokens: int = typer.Option(128, "--max-tokens", help="Max output tokens."),
):
    """Benchmark concurrent throughput against a running server."""
    import asyncio

    import httpx

    model = _named(url, model)
    console.print(
        f"[bold]Throughput Benchmark[/] — {num_requests} requests, {concurrency} concurrent"
    )

    async def _run():
        limits = httpx.Limits(max_connections=concurrency)
        async with httpx.AsyncClient(
            limits=limits, timeout=120, **http_kwargs(url)
        ) as client:
            semaphore = asyncio.Semaphore(concurrency)
            completed = 0
            total_tokens = 0

            async def _single_req(idx):
                nonlocal completed, total_tokens
                async with semaphore:
                    payload = {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"{uuid.uuid4().hex}: tell me about topic {idx}.",
                            }
                        ],
                        "max_tokens": max_tokens,
                        "stream": False,
                    }
                    try:
                        resp = await client.post(
                            f"{url}/v1/chat/completions",
                            json=payload,
                            headers=auth_headers(url),
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            total_tokens += data.get("usage", {}).get(
                                "completion_tokens", 0
                            )
                            completed += 1
                    except Exception:
                        logger.debug("throughput request %d failed", idx, exc_info=True)

            t0 = time.perf_counter()
            await asyncio.gather(*[_single_req(i) for i in range(num_requests)])
            elapsed = time.perf_counter() - t0

        return elapsed, total_tokens, completed

    elapsed, total_tokens, completed = asyncio.run(_run())
    if completed == 0:
        fail("No successful requests (server unreachable?).", code=1)
    throughput = total_tokens / elapsed if elapsed > 0 else 0
    rps = completed / elapsed if elapsed > 0 else 0

    from ._output import emit, is_json

    if is_json():
        emit(
            {
                "total_time_s": elapsed,
                "completed": completed,
                "failed": num_requests - completed,
                "tokens_per_sec": throughput,
                "requests_per_sec": rps,
                "concurrency": concurrency,
            }
        )
        return

    table = Table(title="Throughput Results")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Total time", f"{elapsed:.2f}s")
    table.add_row("Completed", str(completed))
    table.add_row("Failed", str(num_requests - completed))
    table.add_row("Tokens/sec", f"{throughput:.1f}")
    table.add_row("Requests/sec", f"{rps:.2f}")
    table.add_row("Concurrency", str(concurrency))
    console.print(table)


@bench_app.command("memory")
def bench_memory(
    url: str = typer.Option(
        "http://localhost:8000",
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Server URL.",
    ),
):
    """Show the running server's memory (this command's own process holds no model)."""
    from ._client import Gateway, GatewayError
    from ._output import emit, is_json

    try:
        memory = Gateway(url).get("/v1/yunshu/status", timeout=5).get("memory") or {}
    except GatewayError as exc:
        if exc.connect:
            unreachable(url)
        fail(f"The server did not give its memory: {exc.detail}", code=1)

    if is_json():
        emit(memory)
        return

    table = Table(title="Server memory", show_lines=True)
    table.add_column("Category", style="bold")
    table.add_column("Value", justify="right")
    for label, key in (
        ("Unified memory", "total_bytes"),
        ("MLX active", "active_bytes"),
        ("MLX peak", "peak_bytes"),
        ("MLX cache", "cache_bytes"),
        ("Server process footprint", "footprint_bytes"),
    ):
        value = memory.get(key)
        table.add_row(label, "-" if value is None else _fmt_bytes(value))
    console.print(table)


def _fmt_bytes(b: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} PB"
