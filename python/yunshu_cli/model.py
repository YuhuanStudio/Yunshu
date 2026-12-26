"""Yunshu CLI — model subcommand.

Local models: list (models directory + Hugging Face cache), pull, info,
benchmark; and load/unload on a running server.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

import typer
from rich.console import Console
from rich.table import Table
from rich.tree import Tree

from yunshu_engine import model_discovery as discovery
from yunshu_engine import model_offer, paths
from yunshu_engine.settings import mask_url_userinfo

from ._client import http_kwargs
from ._output import auth_headers, emit, fail, is_json

console = Console()
model_app = typer.Typer(help="Model management.", no_args_is_help=True)


def _get_models_dir() -> Path:
    """YUNSHU_MODELS_DIR, else ~/.yunshu/models."""
    return paths.models_dir()


def _format_size(size_bytes: float) -> str:
    """Format bytes to human-readable size."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


@model_app.command("list")
def list_models(
    models_dir: str | None = typer.Option(
        None, "--dir", "-d", help="Models directory (default: YUNSHU_MODELS_DIR)."
    ),
    hf_cache: bool = typer.Option(
        True,
        "--hf-cache/--no-hf-cache",
        help="Also list models already in the Hugging Face cache.",
    ),
    url: str | None = typer.Option(
        None,
        "--url",
        "-u",
        envvar="YUNSHU_GATEWAY_URL",
        help="Gateway URL; when provided, list models reported by the running server "
        "instead of scanning the local disk.",
    ),
):
    """List models on disk (models directory + Hugging Face cache), or on a server."""
    # If --url is supplied, query the live gateway. Otherwise scan the disk.
    if url:
        import httpx

        try:
            resp = httpx.get(
                f"{url.rstrip('/')}/v1/models",
                headers=auth_headers(url),
                timeout=5,
                **http_kwargs(url),
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            fail(f"Error querying {url}: {e}", code=1)
        models = data.get("data", []) if isinstance(data, dict) else (data or [])

        if is_json():
            emit({"models": models, "source": url})
            return
        if not models:
            console.print("[dim]No models reported by the server.[/]")
            return
        table = Table(title=f"Models on {mask_url_userinfo(url)}")
        table.add_column("ID", style="bold cyan")
        table.add_column("Owned By", style="dim")
        table.add_column("Object")
        for m in models:
            table.add_row(
                str(m.get("id", "")),
                str(m.get("owned_by", "")),
                str(m.get("object", "")),
            )
        console.print(table)
        console.print(
            f"\n[dim]Total: {len(models)} models on {mask_url_userinfo(url)}[/]"
        )
        return

    base = Path(models_dir).expanduser() if models_dir else _get_models_dir()
    models = discovery.scan_models_dir(base) + (
        discovery.scan_hf_cache() if hf_cache else []
    )

    reasons: dict[str, str | None] = {
        m["name"]: model_offer.reason_left_out(m["path"], m["type"]) for m in models
    }
    for name, listed in model_offer.aliases(
        [(m["name"], m["path"]) for m in models if not reasons[m["name"]]]
    ).items():
        reasons[name] = f"same weights as {listed}"
    if is_json():
        rows = [{**m, "left_out": reasons[m["name"]]} for m in models]
        emit({"models": rows, "models_dir": str(base)})
        return
    if not models:
        where = " or the Hugging Face cache" if hf_cache else ""
        console.print(f"[yellow]No models found[/] in {base}{where}.")
        console.print("[dim]Download one with: yunshu pull <org/name>[/]")
        return

    table = Table(title="Local models")
    table.add_column("Model", style="bold cyan")
    table.add_column("Type")
    table.add_column("Size", justify="right")
    table.add_column("Where", style="dim")
    hidden = [(m["name"], reasons[m["name"]]) for m in models if reasons[m["name"]]]
    models = [m for m in models if not reasons[m["name"]]]
    for m in models:
        where = "models dir" if m["source"] == "models-dir" else "HF cache"
        table.add_row(m["name"], m["type"], _format_size(m["size"]), where)
    console.print(table)
    console.print(
        f"\n[dim]{len(models)} models. Models dir: {base}. "
        "Serve one with: yunshu serve -m <path or repo id>[/]"
    )
    if hidden:
        console.print(f"\n[dim]Left out ({len(hidden)}):[/]")
        for name, why in hidden:
            console.print(
                f"[dim]  {name}: {model_offer.REASONS.get(why or '', why)}[/]"
            )


@model_app.command("starters")
def starters():
    """Models that passed the real-server receipt, and which of them fit this Mac's memory."""
    from yunshu_gateway.diagnostics.common import _sysctl
    from yunshu_gateway.starters import starters_for

    total = int(_sysctl("hw.memsize") or 0)
    ram = total / 1024**3 if total else None
    rows = starters_for()
    if is_json():
        emit({"ram_gb": ram, "starters": rows})
        return
    table = Table(title="Starter models")
    for col in ("Model", "Role", "Weights", "Fits"):
        table.add_column(col)
    for r in rows:
        fits = {"fits": "yes", "tight": "tight", "wont_fit": "no"}[r["verdict"]]
        table.add_row(
            r["repo"],
            r["role"] + (" (recommended)" if r["recommended"] else ""),
            f"{r['weights_gb']:.1f} GB",
            fits,
        )
    console.print(table)
    console.print("[dim]Download one with: yunshu pull <model>[/]")


def _download_failure(repo_id: str, exc: Exception) -> str:
    """One readable line for a failed download: the Hub's own text is a multi-line request dump with a request id."""
    name = type(exc).__name__
    text = str(exc)
    if (
        name == "RepositoryNotFoundError"
        or "Repository Not Found" in text
        or "404" in text
    ):
        why = (
            f"{repo_id} was not found on the Hugging Face Hub. Check the spelling (`org/name`); for a private "
            "or gated repository, run `hf auth login` or set HF_TOKEN."
        )
    elif name in ("GatedRepoError",) or "gated" in text.lower() or "403" in text:
        why = (
            f"{repo_id} is gated or needs permission. Accept its terms on huggingface.co, then run "
            "`hf auth login` or set HF_TOKEN."
        )
    elif (
        name in ("LocalEntryNotFoundError", "ConnectError", "ConnectionError")
        or "connect" in text.lower()
    ):
        why = "the Hugging Face Hub is unreachable. Check the network (or set YUNSHU_HF_ENDPOINT for a mirror) and run the same command again to resume."
    elif "No space left" in text:
        why = "the disk is full. Free space or use `--dir <other disk>`, then run the same command again to resume."
    else:
        why = f"{text.strip().splitlines()[0] if text.strip() else name}. Run the same command again to resume."
    return f"Download of {repo_id} failed: {why}"


def pull(
    repo_id: str = typer.Argument(
        help="Hugging Face repo id, e.g. mlx-community/Qwen3.5-9B-MLX-4bit."
    ),
    models_dir: str | None = typer.Option(
        None, "--dir", "-d", help="Download under this directory (default: models dir)."
    ),
    revision: str | None = typer.Option(
        None,
        "--revision",
        "-r",
        help="Branch, tag or commit; resolve it even when the model is already cached.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Download even if the model is already on disk, or does not fit this Mac. Only "
        "missing or changed files are fetched; nothing is deleted.",
    ),
):
    """Download a model from Hugging Face into the models directory.

    Refuses to download a model that is already on disk (models directory or
    Hugging Face cache); an interrupted download is resumed.
    """
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(repo_id)
    except HFValidationError:
        fail(f"Invalid Hugging Face repo id: {repo_id!r}.", code=2)
    parts = repo_id.split("/")
    if len(parts) != 2 or not all(parts):
        fail(f"Expected a Hugging Face repo id like org/name, got {repo_id!r}.", code=2)
    base = Path(models_dir).expanduser() if models_dir else _get_models_dir()
    target = base / parts[0] / parts[1]

    # A complete directory/cache proves availability, not the requested revision.
    # Let the Hub resolve explicit revisions; unchanged blobs are still reused.
    if not force and revision is None:
        for candidate in (target, base / parts[1]):
            if discovery.weights_complete(candidate)[0]:
                emit(
                    {"status": "present", "path": str(candidate), "repo_id": repo_id},
                    human=lambda c=candidate: console.print(
                        f"[green]Already downloaded[/] at {c} — not downloading "
                        f"again.\nServe it with: [bold]yunshu serve -m {c}[/]\n"
                        "[dim](--force re-checks the files against the Hub.)[/]"
                    ),
                )
                return
        cached = discovery.hf_cached_snapshot(repo_id)
        if cached is not None:
            emit(
                {"status": "present", "path": str(cached), "repo_id": repo_id},
                human=lambda: console.print(
                    f"[green]Already in the Hugging Face cache[/] at {cached} — not "
                    f"downloading again.\nServe it with: [bold]yunshu serve -m "
                    f"{repo_id}[/]\n[dim](--force also copies it into {base}.)[/]"
                ),
            )
            return

    fit = _check_fit(repo_id, revision, target, force)
    if not is_json():
        verb = "Resuming" if target.exists() else "Downloading"
        console.print(f"[bold]{verb}[/] {repo_id} → {target}")
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo_id=repo_id, local_dir=str(target), revision=revision)
    except Exception as e:  # noqa: BLE001
        logger.debug("Model download failed for %s", repo_id, exc_info=True)
        fail(_download_failure(repo_id, e), code=1)
    done, reason = discovery.weights_complete(target)
    if not done:
        fail(f"Download finished but the model looks incomplete: {reason}.", code=1)
    model_type = discovery.model_type_name(target)
    emit(
        {
            "status": "downloaded",
            "fit": fit,
            "revision": revision,
            "path": str(target),
            "repo_id": repo_id,
            "type": model_type,
        },
        human=lambda: console.print(
            f"[green]✓ Downloaded[/] {repo_id} ({model_type}) → {target}\n"
            f"Serve it with: [bold]yunshu serve -m {target}[/]"
        ),
    )


def _check_fit(
    repo_id: str, revision: str | None, target: Path, force: bool
) -> dict | None:
    """Say the size and whether the model fits before downloading; stop when it cannot work."""
    from yunshu_gateway.model_fit import describe, remote_fit

    try:
        fit = remote_fit(repo_id, revision, target)
    except Exception as e:  # noqa: BLE001 - the download itself reports what is wrong
        logger.debug("could not check %s before downloading", repo_id, exc_info=True)
        if not is_json():
            console.print(
                f"[yellow]Could not check the size of {repo_id}: {type(e).__name__}[/]"
            )
        return None
    if not is_json():
        console.print(describe(fit), markup=False, soft_wrap=True)
    if not fit["disk_ok"]:
        fail(
            f"Not enough disk space for {repo_id}: {fit['disk_needed_bytes'] / 1024**3:.1f} GiB "
            f"needed, {fit['disk_free_bytes'] / 1024**3:.1f} GiB free.",
            code=1,
            fit=fit,
        )
    if not force and (fit.get("memory") or {}).get("verdict") == "wont_fit":
        fail(
            f"{repo_id} does not fit this Mac: {fit['memory']['reason']}. Pick a smaller or more "
            "quantized model (`yunshu model starters`), or pass --force to download it anyway.",
            code=1,
            fit=fit,
        )
    return fit


# `yunshu pull` is the command; `yunshu model download` stays as its alias.
model_app.command("download", hidden=True)(pull)


def resolve_info_model(model: str) -> Path:
    """Resolve the same local inventory shown by list, refusing ambiguous names."""
    direct = Path(model).expanduser()
    if direct.is_dir() and discovery.is_model_dir(direct):
        return direct
    base = _get_models_dir()
    exact = base / model
    if exact.is_dir() and discovery.is_model_dir(exact):
        return exact
    models = discovery.scan_models_dir(base) + discovery.scan_hf_cache()
    # Full org/name IDs take precedence over fuzzy matches.
    matches = [m for m in models if m["name"] == model]
    if not matches:
        matches = [m for m in models if model.casefold() in m["name"].casefold()]
    unique = {Path(m["path"]).resolve(): m for m in matches}
    if len(unique) == 1:
        return next(iter(unique))
    if unique:
        names = ", ".join(sorted(m["name"] for m in unique.values()))
        fail(
            f"Model name {model!r} is ambiguous: {names}. Use a full path or org/name.",
            code=2,
        )
    fail(
        f"Model not found: {model}. Run yunshu model list to see local models.", code=1
    )
    raise AssertionError("fail exits")


@model_app.command("info")
def model_info(
    model: str = typer.Argument(help="Model name or path."),
):
    """Show detailed model information."""
    model_path = resolve_info_model(model)

    config_path = model_path / "config.json"
    model_type = discovery.model_type_name(model_path)
    total_size = sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file())
    num_files = sum(1 for f in model_path.rglob("*") if f.is_file())
    safetensors_files = list(model_path.rglob("*.safetensors"))

    cfg = {}
    if config_path.exists():
        try:
            with open(config_path) as f:
                cfg = json.load(f)
        except (OSError, json.JSONDecodeError):
            logger.debug("failed to parse config.json", exc_info=True)

    if is_json():
        emit(
            {
                "name": model_path.name,
                "type": model_type,
                "path": str(model_path),
                "total_size": total_size,
                "num_files": num_files,
                "safetensors": len(safetensors_files),
                "config": cfg,
            }
        )
        return

    # Build info tree
    tree = Tree(f"[bold cyan]{model_path.name}[/]")

    info = tree.add("[bold]Basic Info[/]")
    info.add(f"Type: [green]{model_type}[/]")
    info.add(f"Path: {model_path}")
    info.add(f"Total Size: {_format_size(total_size)}")
    info.add(f"Files: {num_files}")
    info.add(f"Safetensors: {len(safetensors_files)}")

    if cfg:
        arch = tree.add("[bold]Architecture[/]")
        for key in (
            "architectures",
            "model_type",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "max_position_embeddings",
            "vocab_size",
            "quantization_config",
        ):
            if key in cfg:
                val = cfg[key]
                if isinstance(val, dict):
                    for k, v in val.items():
                        arch.add(f"{key}.{k}: {v}")
                else:
                    arch.add(f"{key}: {val}")

        # Show quantization info
        quant = cfg.get("quantization_config", {})
        if quant:
            qtree = tree.add("[bold]Quantization[/]")
            for k, v in quant.items():
                qtree.add(f"{k}: {v}")

    console.print(tree)


_SRV_URL = typer.Option(
    "http://localhost:8000",
    "--url",
    "-u",
    envvar="YUNSHU_GATEWAY_URL",
    help="Server URL.",
)


@model_app.command("load")
def load_model_cmd(
    model: str = typer.Argument(help="Model id/path to load on the running server."),
    url: str = _SRV_URL,
):
    """Load a model on the running server (POST /v1/models/load)."""
    from .infer import _body, _post

    resp = _post(url, "/v1/models/load", json={"model": model}, timeout=600)
    emit(_body(resp), human=lambda: console.print(f"[green]✓ Loaded[/] {model}"))


@model_app.command("unload")
def unload_model_cmd(
    model: str = typer.Argument(help="Model id to unload from the running server."),
    url: str = _SRV_URL,
):
    """Unload a model from the running server (POST /v1/models/unload/{id})."""
    from .infer import _body, _post

    resp = _post(url, f"/v1/models/unload/{model}", json={})
    emit(_body(resp), human=lambda: console.print(f"[green]✓ Unloaded[/] {model}"))


def measure_turn(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    """One streamed chat request through the running server (the product path: gateway, scheduler, round driver, APC):
    client TTFT, decode tokens per second from the first token to the end, and the server's token counts."""
    from .chat_stream import ChatError, Turn, stream_turn

    turn = Turn()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    try:
        for _ in stream_turn(url, payload, turn):
            pass
    except ChatError as exc:
        if exc.connect:
            fail(f"cannot connect to {url}; start `yunshu serve` first", code=1)
        fail(f"request failed: {exc}", code=1)
    completion = int(turn.usage.get("completion_tokens") or 0)
    decode_s = (turn.t_end - turn.t_first) if turn.t_first and turn.t_end else 0.0
    return {
        "ttft_s": turn.client_ttft(),
        "prompt_tokens": int(turn.usage.get("prompt_tokens") or 0),
        "cached_tokens": int(
            (turn.usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
        "completion_tokens": completion,
        "decode_tok_s": (completion - 1) / decode_s
        if completion > 1 and decode_s > 0
        else 0.0,
    }


@model_app.command("benchmark")
def benchmark_model(
    model: str = typer.Argument(help="Model id served by the running server."),
    prompt_tokens: int = typer.Option(
        128, "--prompt-tokens", help="Approximate prompt length in tokens."
    ),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens to generate."),
    num_runs: int = typer.Option(3, "--runs", "-n", help="Number of runs."),
    warmup: int = typer.Option(1, "--warmup", help="Warmup runs."),
    url: str = _SRV_URL,
):
    """Measure a model through the running server: TTFT and decode speed of the real serving path.

    Every run has its own prompt (a nonce first), so the prefix cache cannot answer it; the per-run
    ``cached`` count shows that."""
    import time

    def prompt_of(nonce: int) -> str:
        return f"[run {nonce}] " + "The quick brown fox jumps over the lazy dog. " * (
            prompt_tokens // 10 + 1
        )

    console.print(f"[bold]Benchmarking[/] {model} at {mask_url_userinfo(url)}")
    stamp = int(time.time())
    for i in range(warmup):
        measure_turn(url, model, prompt_of(stamp * 1000 + i), 16)
    runs = []
    for i in range(num_runs):
        got = measure_turn(url, model, prompt_of(stamp * 1000 + 500 + i), max_tokens)
        runs.append(got)
        console.print(
            f"  Run {i + 1}: ttft {got['ttft_s'] or 0:.3f}s, {got['decode_tok_s']:.1f} tok/s "
            f"({got['completion_tokens']} tokens, {got['prompt_tokens']} prompt, {got['cached_tokens']} cached)"
        )
    speeds = [r["decode_tok_s"] for r in runs]
    ttfts = [r["ttft_s"] or 0.0 for r in runs]
    summary = {
        "model": model,
        "runs": num_runs,
        "avg_tok_s": sum(speeds) / len(speeds) if speeds else 0.0,
        "min_tok_s": min(speeds, default=0.0),
        "max_tok_s": max(speeds, default=0.0),
        "avg_ttft_s": sum(ttfts) / len(ttfts) if ttfts else 0.0,
        "prompt_tokens": runs[0]["prompt_tokens"] if runs else 0,
        "output_tokens": max_tokens,
    }
    if is_json():
        emit(summary)
        return
    table = Table(title=f"Benchmark Results: {model}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Avg decode", f"{summary['avg_tok_s']:.1f} tok/s")
    table.add_row(
        "Min / Max", f"{summary['min_tok_s']:.1f} / {summary['max_tok_s']:.1f} tok/s"
    )
    table.add_row("Avg TTFT", f"{summary['avg_ttft_s']:.3f} s")
    table.add_row("Runs", str(num_runs))
    table.add_row("Prompt tokens", str(summary["prompt_tokens"]))
    table.add_row("Output tokens", str(max_tokens))
    console.print(table)


@model_app.command("rm")
def remove_model(
    model: str = typer.Argument(help="Exact model name under the models directory."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirm removal."),
):
    """Remove a downloaded model. HF cache and external/symlinked models are kept."""
    import shutil

    base = _get_models_dir().resolve()
    # Deletion uses exact inventory names only, never fuzzy resolution or arbitrary paths.
    matches = [m for m in discovery.scan_models_dir(base) if m["name"] == model]
    if not matches:
        fail(
            f"No downloaded model named {model!r} in {base}. List what is there with `yunshu model list`.",
            code=1,
            kind="not_found",
        )
    target = Path(matches[0]["path"])
    if (
        not target.resolve().is_relative_to(base)
        or target.is_symlink()
        or target.parent.is_symlink()
    ):
        fail(
            "Refusing to remove a symlinked or external model. Manage its source directly.",
            code=2,
        )
    if not yes:
        if is_json():
            fail("Removal needs --yes: yunshu model rm <org/name> --yes", code=2)
        if not typer.confirm(f"Remove {model} from {target}?"):
            emit(
                {"removed": False, "name": model},
                human=lambda: typer.echo("Kept model."),
            )
            return
    try:
        shutil.rmtree(target)
    except OSError as exc:
        fail(f"Cannot remove {target}: {exc}. Check directory permissions.")
    emit(
        {"removed": True, "name": model, "path": str(target)},
        human=lambda: typer.echo(f"Removed {model}"),
    )


model_app.command("pull")(pull)
model_app.command("show")(model_info)
