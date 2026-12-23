"""Yunshu CLI: ``tune`` subcommand.

``yunshu tune spec MODEL`` picks the speculation mode for a model by measuring it: spec off, the checkpoint's MTP head and a DFlash2 drafter (those
the checkpoint offers) each run the same short workload (prose, code, math and the user's own prompts, one row and several concurrent rows) on a
server started through the normal ``yunshu serve`` path, and the decode speeds are compared. ``--write`` saves the winner as ``YUNSHU_DRAFT``.
The mode never changes the output (spec on == spec off); only the speed differs, and which mode is fastest depends on the model, the machine and
the kind of text.
"""

from __future__ import annotations

import contextlib
import math
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from ._output import emit, fail

console = Console()
tune_app = typer.Typer(
    help="Measure and pick engine settings automatically.", no_args_is_help=True
)
READY_TIMEOUT_S = 1800.0


def _free_port(preferred: int | None) -> int:
    if preferred:
        return preferred
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def memory_shortfall(model: Path) -> str:
    """Why a second copy of ``model`` does not fit now; "" when it does (or cannot be told)."""
    from yunshu_engine.memory_admission import host_room

    weights = sum(f.stat().st_size for f in model.glob("*.safetensors"))
    # not what running programs hold idle: the model of the running server is that
    free = host_room(squeeze=False)
    if not weights or free is None or weights * 1.1 < free:
        return ""
    return (
        f"The measuring server loads its own copy of {model.name}, about {weights / 2**30:.0f} GB, "
        f"and {free / 2**30:.0f} GB are free (memory that open programs keep, but do not use now, is not counted). "
        "Stop the running server (`yunshu service stop`) or other programs first, or pass --force."
    )


def serve_command(model: Path, port: int) -> list[str]:
    """The command of a measuring server: the normal ``yunshu serve`` on this Mac only, no console."""
    return [
        sys.executable,
        "-I",  # keep the inherited working directory off sys.path (splash 344c0999)
        "-m",
        "yunshu_cli",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-console",
    ]


class _Server:
    """``yunshu serve`` for one mode on a private port, started through the CLI's own entry point (the engine's normal path) and
    killed as a process group on exit."""

    def __init__(self, model: Path, mode: Any, port: int, log_path: Path):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("YUNSHU_DRAFT", "YUNSHU_DRAFT_BITS")
        }
        # A token of its own: whatever the user's config says, this run can ask its server.
        token = secrets.token_urlsafe(24)
        self.headers = {"Authorization": f"Bearer {token}"}
        env.update(YUNSHU_CONSOLE="0", YUNSHU_AUTH_TOKEN=token, **dict(mode.env))
        if mode.setting:  # "" is the engine's own default (a target variant is measured as the user would run it)
            env["YUNSHU_DRAFT"] = mode.setting
        self.log = open(log_path, "w")  # noqa: SIM115
        self.url = f"http://127.0.0.1:{port}"
        self.proc = subprocess.Popen(
            serve_command(model, port),
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.log_path = log_path

    def wait_ready(self) -> None:
        import httpx

        deadline = time.monotonic() + READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-600:]
                raise RuntimeError(
                    f"the server exited with code {self.proc.returncode}: {tail}"
                )
            with contextlib.suppress(httpx.HTTPError):
                status = httpx.get(
                    self.url + "/v1/models",
                    headers=self.headers,
                    timeout=3,
                    trust_env=False,
                ).status_code
                if status == 200:
                    return
                if status in (401, 403):  # waiting longer would not change it
                    raise RuntimeError(
                        f"the server refused this run's token ({status})"
                    )
            time.sleep(1.0)
        raise RuntimeError("the server did not become ready")

    def close(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            self.proc.wait(30)
        self.log.close()


def _render(rows: list[dict[str, Any]], winner: str) -> None:
    cells = list(next(iter(rows))["tok_s"])
    tbl = Table(title="Decode speed per stream (tok/s, and the ratio to spec off)")
    tbl.add_column("mode")
    for cell in cells:
        tbl.add_column(cell, justify="right")
    tbl.add_column("mean", justify="right")
    tbl.add_column("worst", justify="right")
    for row in rows:
        values = [
            f"{row['tok_s'][c]:.1f}"
            + ("" if row["mode"] == "off" else f" ({row['ratio'][c]:.2f}x)")
            for c in cells
        ]
        mark = " *" if row["mode"] == winner else ""
        tbl.add_row(
            row["mode"] + mark,
            *values,
            f"{row['geomean']:.2f}x",
            f"{row['worst']:.2f}x",
        )
    console.print(tbl)


@tune_app.command("spec")
def tune_spec(
    model_ref: str = typer.Argument(
        help="Model path, name or Hugging Face ID of a local model."
    ),
    prompts: Path | None = typer.Option(
        None,
        "--prompts",
        help="A file of your own prompts, one per line, measured beside the built-in ones.",
    ),
    rows: str = typer.Option(
        "1,4", "--rows", help="Concurrent streams to measure (comma list)."
    ),
    tokens: str = typer.Option(
        "256,1024",
        "--tokens",
        help="Reply lengths to measure (comma list): a short one and a long generation.",
    ),
    models_dir: Path | None = typer.Option(
        None,
        "--models-dir",
        help="Where to look for a DFlash2 drafter and other quantizations besides beside the model.",
    ),
    port: int | None = typer.Option(
        None, "--port", help="Port of the measuring servers (default: a free one)."
    ),
    drafters: bool = typer.Option(
        False,
        "--drafters",
        help="Also compare every matching DFlash2 drafter on disk and the drafter weight precisions (bf16, 8, 4 bit). The output is the same for all of them; the fastest may be written.",
    ),
    targets: bool = typer.Option(
        False,
        "--targets",
        help="Also measure other quantizations of this model on disk. Their output differs (quantization changes the numbers): they are reported with a quality note and never written.",
    ),
    write: bool = typer.Option(
        False,
        "--write",
        help="Save the winning mode (and drafter) as YUNSHU_DRAFT / YUNSHU_DRAFT_BITS in the user config file.",
    ),
    modes_only: bool = typer.Option(
        False, "--list", help="Only list the modes and variants this model offers."
    ),
    force: bool = typer.Option(
        False, "--force", help="Measure even when the free memory looks too small."
    ),
) -> None:
    """Measure spec off, MTP and DFlash2 (and with --drafters / --targets the weight variants) on this model and show which is fastest."""
    from yunshu_engine import settings, spec_tune

    from .model import resolve_info_model

    model = resolve_info_model(model_ref)
    modes = spec_tune.available_modes(model, models_dir)
    extra = []
    if drafters:
        default = next((m.setting for m in modes if m.name == "dflash"), None)
        extra = [
            m
            for m in spec_tune.drafter_variants(model, models_dir)
            if not (
                m.setting == default and dict(m.env).get("YUNSHU_DRAFT_BITS") == "8"
            )
        ]  # the default drafter at the default precision is the "dflash" mode above
    variants = spec_tune.target_variants(model, models_dir) if targets else []
    if modes_only:

        def _human_modes() -> None:
            for m in [*modes, *extra]:
                console.print(f"{m.name}: {m.detail}")
            for v in variants:
                console.print(f"other quantization: {v}")

        emit(
            {
                "model": str(model),
                "modes": [m.__dict__ for m in modes],
                "drafter_variants": [m.__dict__ for m in extra],
                "target_variants": [str(v) for v in variants],
            },
            human=_human_modes,
        )
        return
    if len(modes) < 2:
        fail(
            f"{model.name} offers no speculative mode (no MTP head and no matching DFlash2 drafter), so spec off is the only choice.",
            code=1,
        )
    if not force and (short := memory_shortfall(model)):
        fail(short, code=1)
    work = spec_tune.workloads(
        spec_tune.parse_prompts(prompts.read_text()) if prompts else {}
    )
    row_counts = [int(x) for x in rows.split(",") if x.strip()]
    lengths = [int(x) for x in tokens.split(",") if x.strip()]

    def measure(target: Path, mode: Any) -> dict[str, float]:
        console.print(f"[bold]{mode.name}[/] ({mode.detail}): starting the server")
        server = _Server(
            target,
            mode,
            _free_port(port),
            Path(f"/tmp/yunshu-tune-{abs(hash((str(target), mode.name)))}.log"),
        )
        try:
            server.wait_ready()
            import httpx

            with httpx.Client(
                base_url=server.url,
                headers=server.headers,
                timeout=600,
                trust_env=False,
            ) as client:
                name = client.get("/v1/models").json()["data"][0]["id"]
                return spec_tune.measure_server(
                    client,
                    name,
                    work,
                    row_counts,
                    lengths,
                    progress=lambda line: console.print(f"  {mode.name}: {line}"),
                )
        except Exception as exc:  # noqa: BLE001
            fail(f"{mode.name}: {exc}", code=1)
        finally:
            server.close()

    results: dict[str, dict[str, float]] = {}
    for mode in [*modes, *extra]:
        results[mode.name] = measure(model, mode)
    rows_out = spec_tune.table(results)
    winner = spec_tune.pick_winner(rows_out)
    chosen = next(m for m in [*modes, *extra] if m.name == winner)
    best = max(rows_out, key=lambda r: r["geomean"])
    other = []
    for variant in variants:
        cells = measure(
            variant,
            spec_tune.Mode("auto", "", "the engine's default for this checkpoint"),
        )
        ratios = [
            cells[k] / results[best["mode"]][k]
            for k in cells
            if k in results[best["mode"]]
        ]
        other.append(
            {
                "model": variant.name,
                "path": str(variant),
                "tok_s": cells,
                "vs_best": math.exp(sum(math.log(r) for r in ratios) / len(ratios))
                if ratios
                else None,
                "quality": spec_tune.quality_note(variant),
            }
        )
    written: dict[str, str] | None = None
    if write:
        written = {
            "YUNSHU_DRAFT": chosen.setting
            if chosen.name == "off" or chosen.name == "mtp"
            else os.path.abspath(chosen.setting)
        }
        for key, value in chosen.env:
            written[key] = value
        for key, value in written.items():
            settings.write_config_value(key, value, None)

    def _human_result() -> None:
        _render(rows_out, winner)
        console.print(
            f"Fastest: [bold]{winner}[/]  (YUNSHU_DRAFT={chosen.setting}{''.join(f' {k}={v}' for k, v in chosen.env)})"
        )
        _render_variants(other, model.name)
        console.print(
            "Saved to the config file; it applies when the model is next loaded."
            if written
            else "Run again with --write to save it."
        )

    emit(
        {
            "model": str(model),
            "winner": winner,
            "setting": chosen.setting,
            "table": rows_out,
            "target_variants": other,
            "written": written,
        },
        human=_human_result,
    )


def _render_variants(other: list[dict[str, Any]], current: str) -> None:
    """Other quantizations of this model: speed against the fastest run above and the cached quality number. Never written."""
    if not other:
        return
    tbl = Table(
        title=f"Other quantizations of {current} (output differs: you choose, nothing is written)"
    )
    for col in ("model", "speed vs the fastest above", "quality"):
        tbl.add_column(col)
    for row in other:
        tbl.add_row(
            row["model"],
            "-" if row["vs_best"] is None else f"{row['vs_best']:.2f}x",
            row["quality"],
        )
    console.print(tbl)
