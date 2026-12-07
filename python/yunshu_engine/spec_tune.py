"""Pick the speculation mode (off, the checkpoint's MTP head, a DFlash2 drafter) by measuring it on the user's own model.

The mode is the user's choice (``YUNSHU_DRAFT``: ``off``, ``mtp`` or a drafter directory). Which one is fastest depends on the model, the
machine and the workload, and none of them changes the output (spec on == spec off), so this measures instead of guessing: for each
available mode a server is started through the normal ``yunshu serve`` path, a short workload (prose, code, math and the user's own prompts)
decodes on it with one row and with several concurrent rows, and the decode speeds are compared with the spec-off run.

This module is the engine-independent part: which modes a checkpoint offers, the workloads, the speed measurement against any OpenAI-style
server, and the table and the winner. ``yunshu tune spec`` (``yunshu_cli/tune.py``) starts the servers; the console runs that command.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Short representative prompts. They are not benchmarks of quality: they set the kind of text a model writes (long prose, code,
# step-by-step arithmetic) so that the speculative modes, whose speed depends on how predictable the text is, are tried on each.
BUILTIN_PROMPTS: dict[str, str] = {
    "prose": (
        "Write a long, detailed short story about a lighthouse keeper who finds a message in a bottle. Describe the sea, the weather "
        "and the keeper's thoughts in full paragraphs, and do not stop early."
    ),
    "code": (
        "Write a Python module with a class that parses and validates configuration files in TOML and JSON, with type hints, "
        "docstrings, error handling and a command line entry point. Show the complete code."
    ),
    "math": (
        "A shop sells pencils at 3 for 45 cents and notebooks at 2 dollars each. Maria buys 12 pencils and 5 notebooks, pays with a "
        "20-dollar bill and gets her change in quarters. How many quarters does she get? Work it out step by step, then check the "
        "arithmetic a second time and explain each check in full sentences."
    ),
}
MODES = ("off", "mtp", "dflash")


@dataclass(frozen=True)
class Mode:
    name: (
        str  # off | mtp | dflash, or a drafter variant ("dflash <drafter dir name> q4")
    )
    setting: str  # the YUNSHU_DRAFT value that selects it: "off", "mtp" or the drafter directory
    detail: str = ""
    env: tuple[
        tuple[str, str], ...
    ] = ()  # further settings the variant needs (YUNSHU_DRAFT_BITS)


def available_modes(
    model_path: str | Path, models_dir: str | Path | None = None
) -> list[Mode]:
    """The modes this checkpoint offers on this machine: spec off always; the MTP head when the checkpoint has one; a DFlash2 drafter
    when one matching the target is on disk (the models directory, beside the target or in the Hugging Face cache). A family with no
    speculative path offers only ``off``."""
    from yunshu_engine import spec_select
    from yunshu_engine.arch import registry
    from yunshu_engine.mtp_checkpoint import is_mtp_capable

    modes = [Mode("off", "off", "no drafting")]
    root = Path(model_path)
    try:
        config = json.loads((root / "config.json").read_text())
    except (OSError, ValueError):
        return modes
    text = config.get("text_config") or config
    model_type = config.get("model_type") or text.get("model_type")
    if not registry.is_spec_model_type(model_type):
        return modes
    if is_mtp_capable(str(root)):
        modes.append(Mode("mtp", "mtp", "the checkpoint's MTP head"))
    drafter = spec_select.find_dflash_drafter(
        config, Path(models_dir) if models_dir else None, root
    )
    if drafter:
        modes.append(Mode("dflash", drafter, f"DFlash2 drafter {Path(drafter).name}"))
        if is_mtp_capable(str(root)):
            modes.append(
                Mode(
                    "dmtp",
                    "dmtp",
                    "the MTP head and the DFlash2 drafter together: each round runs whichever is faster on your text (training-free)",
                )
            )
    return modes


def parse_prompts(text: str) -> dict[str, str]:
    """The user's own prompts: one per non-empty line (a JSON line ``{"prompt": ..}`` or ``"text"`` is read as that string)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line[0] in '{"':
            try:
                value = json.loads(line)
            except ValueError:
                value = line
            line = (
                str(value.get("prompt", "")) if isinstance(value, dict) else str(value)
            )
        if line:
            out[f"yours-{len(out) + 1}"] = line
    return out


def workloads(user_prompts: dict[str, str] | None = None) -> dict[str, str]:
    """The built-in kinds, then the user's prompts."""
    return {**BUILTIN_PROMPTS, **(user_prompts or {})}


def variant(prompt: str, row: int, rep: int) -> str:
    """A prompt that is the same text for every mode but differs per row and repetition, so a prefix cache never answers a measured request."""
    return f"[session {row}-{rep}] {prompt}"


def stream_decode_tps(
    client: Any, body: dict[str, Any], *, clock: Callable[[], float] = time.monotonic
) -> tuple[float, int]:
    """One streamed chat request against an OpenAI-style server: (decode tokens per second, tokens). Decode is the first streamed token to
    the last (the time to the first token is prefill), counting reasoning text as output."""
    first = last = None
    tokens = 0
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={**body, "stream": True, "stream_options": {"include_usage": True}},
    ) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines():
            line = raw.strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or {}
            tokens = int(usage.get("completion_tokens") or tokens)
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    last = clock()
                    if first is None:
                        first = last
    if first is None or last is None or last <= first or tokens < 2:
        raise RuntimeError(f"no decode timing ({tokens} tokens)")
    return (tokens - 1) / (last - first), tokens


def measure_server(
    client: Any,
    model: str,
    prompts: dict[str, str],
    rows: Sequence[int] = (1, 4),
    lengths: Sequence[int] = (256, 1024),
    reps: int = 2,
    progress: Callable[[str], None] | None = None,
) -> dict[str, float]:
    """Decode speed (median tokens per second per stream) of every (workload, rows, length) cell on a running server; the first repetition of a
    cell is a warm-up. Keys read ``"prose x1 @256"``: a short reply and a long one (a long generation is where a drafter's cost is paid back or
    not, and where it can lose ground as the context grows)."""
    cells: dict[str, float] = {}
    for kind, prompt in prompts.items():
        for n in rows:
            for length in lengths:
                speeds: list[float] = []
                for rep in range(reps + 1):
                    bodies = [
                        {
                            "model": model,
                            "messages": [
                                {"role": "user", "content": variant(prompt, row, rep)}
                            ],
                            "max_tokens": length,
                            "temperature": 0,
                        }
                        for row in range(n)
                    ]
                    with ThreadPoolExecutor(n) as pool:
                        got = list(
                            pool.map(lambda b: stream_decode_tps(client, b)[0], bodies)
                        )
                    if rep:
                        speeds.extend(got)
                key = f"{kind} x{n} @{length}"
                cells[key] = statistics.median(speeds)
                if progress:
                    progress(f"{key}: {cells[key]:.1f} tok/s per stream")
    return cells


def table(results: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """One row per mode: its speeds, the ratio to spec off in every cell, the geometric mean of those ratios and the worst one.
    ``results`` maps a mode name to its cells; ``off`` must be present."""
    if "off" not in results:
        raise ValueError("the comparison needs the spec-off run")
    base = results["off"]
    rows = []
    for mode, cells in results.items():
        ratios = {k: cells[k] / base[k] for k in base if k in cells and base[k] > 0}
        rows.append(
            {
                "mode": mode,
                "tok_s": dict(cells),
                "ratio": ratios,
                "geomean": math.exp(
                    sum(math.log(r) for r in ratios.values()) / len(ratios)
                )
                if ratios
                else 1.0,
                "worst": min(ratios.values()) if ratios else 1.0,
            }
        )
    return rows


def pick_winner(rows: list[dict[str, Any]]) -> str:
    """The mode with the best geometric-mean speed-up over spec off. A mode that is slower than off in some cell can still win on the
    mean (the table shows its worst cell); spec off wins when nothing beats it."""
    winner: str = max(rows, key=lambda r: (r["geomean"], r["mode"] == "off"))["mode"]
    return winner


DRAFT_BITS = (
    0,
    8,
    4,
)  # YUNSHU_DRAFT_BITS: the shipped bf16 weights, 8-bit (the default), 4-bit


def drafter_variants(
    model_path: str | Path, models_dir: str | Path | None = None
) -> list[Mode]:
    """Every DFlash2 drafter matching the target (the shipped one and any quantized derivative found on disk or in the cache) at every
    drafter weight precision the engine offers (``YUNSHU_DRAFT_BITS``). The output is the same for every one of them (the target's verify
    decides each token), so only the speed differs and the fastest may be written."""
    from yunshu_engine import spec_select

    root = Path(model_path)
    try:
        config = json.loads((root / "config.json").read_text())
    except (OSError, ValueError):
        return []
    out = []
    for drafter in spec_select.find_dflash_drafters(
        config, Path(models_dir) if models_dir else None, root
    ):
        for bits in DRAFT_BITS:
            label = {0: "bf16", 8: "q8", 4: "q4"}[bits]
            out.append(
                Mode(
                    f"dflash {Path(drafter).name} {label}",
                    drafter,
                    f"drafter weights {label}",
                    (("YUNSHU_DRAFT_BITS", str(bits)),),
                )
            )
    return out


_QUANT_KEYS = (
    "quantization",
    "quantization_config",
    "torch_dtype",
    "dtype",
    "_name_or_path",
    "transformers_version",
    "architectures",
)


def _fingerprint(config: dict) -> str:
    """The checkpoint's identity without its quantization: the same architecture, sizes and vocabulary."""
    text = config.get("text_config") or config
    keep = {
        k: v
        for k, v in sorted(text.items())
        if k not in _QUANT_KEYS and not isinstance(v, dict | list)
    }
    return json.dumps(
        {"model_type": config.get("model_type"), **keep}, sort_keys=True, default=str
    )


def target_variants(
    model_path: str | Path, models_dir: str | Path | None = None
) -> list[Path]:
    """Other quantizations of the same target on disk: model directories whose configuration is the target's apart from its quantization
    (same architecture, layers, sizes and vocabulary). Their output differs from the target's (quantization changes the numbers), so they are
    compared, never written."""
    from yunshu_engine.paths import models_dir as default_models_dir

    root = Path(model_path).resolve()
    try:
        want = _fingerprint(json.loads((root / "config.json").read_text()))
    except (OSError, ValueError):
        return []
    base = Path(models_dir) if models_dir else default_models_dir()
    found: list[Path] = []
    for pattern in ("*", "*/*"):
        for cand in sorted(base.glob(pattern)):
            if not cand.is_dir() or cand.resolve() == root or cand in found:
                continue
            try:
                cfg = json.loads((cand / "config.json").read_text())
            except (OSError, ValueError):
                continue
            if "dflash_config" in cfg or not any(cand.glob("*.safetensors")):
                continue
            if _fingerprint(cfg) == want:
                found.append(cand)
    return found


def quality_note(model_path: str | Path) -> str:
    """A short quality note from a number already measured for this checkpoint (``quality.json`` in its directory, written by the evaluation
    tools: ``{"kld": .., "famcheck": ..}``); the tuner measures no quality itself."""
    try:
        data = json.loads((Path(model_path) / "quality.json").read_text())
    except (OSError, ValueError):
        return "no quality number cached (run `yunshu eval`)"
    parts = [f"{k} {data[k]}" for k in ("kld", "famcheck") if k in data]
    return ", ".join(parts) or "no quality number cached (run `yunshu eval`)"
