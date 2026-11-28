"""N-7: cross-family isolation. Family B's logits after family A's full install path equal B alone, bit for bit.

``python family_isolation_matrix.py matrix OUT.json`` runs the A x B matrix (every run is its own process, so the
process-global patches of A are all there is to leak); ``child B [--after A]`` is one cell. Run through gpuq.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

TINY = (host.MODELS_SECONDARY / "tiny")
REQUIRED = ("qwen35", "flashnext", "generic", "gemma4")
OPTIONAL = ("glm5", "dsv4")


def cells(families: list[str]) -> list[tuple[str, str | None]]:
    """(B, A): B alone first, then B after every other family."""
    out: list[tuple[str, str | None]] = []
    for b in families:
        out.append((b, None))
        out.extend((b, a) for a in families if a != b)
    return out


def judge(
    digests: dict[tuple[str, str | None], str | None], required: tuple[str, ...]
) -> dict:
    """Per B: ``leaks`` = the A families whose run differs from B alone; a missing required cell fails closed."""
    report: dict = {}
    for b in {k[0] for k in digests}:
        alone = digests.get((b, None))
        leaks = sorted(
            a
            for (bb, a), d in digests.items()
            if bb == b and a is not None and d != alone
        )
        report[b] = {
            "alone": alone,
            "leaks": leaks,
            "ok": alone is not None and not leaks,
        }
    missing = [f for f in required if f not in report or report[f]["alone"] is None]
    return {
        "families": report,
        "missing_required": missing,
        "ok": not missing and all(v["ok"] for v in report.values()),
    }


def _engage(family: str):
    """``_engage_impl`` inside the family's scope, as the engine's load() runs it."""
    from yunshu_engine.arch import registry
    from yunshu_engine.kernels import scope

    config = json.loads((TINY / family / "config.json").read_text())
    with scope.family_scope(registry.load_hooks(config).family):
        return _engage_impl(family)


def _engage_impl(family: str):
    """The engine's load path of one tiny checkpoint: hooks.install_kernels, load, serving kernels."""
    from yunshu_engine import serving_kernels
    from yunshu_engine.arch import registry

    path = TINY / family
    config = json.loads((path / "config.json").read_text())
    hooks = registry.load_hooks(config)
    hooks.install_kernels()
    try:
        from mlx_vlm.utils import load

        model, processor = load(str(path))
    except Exception as vlm_exc:
        try:  # the engine's own VLM load (fp4 experts, checkpoint remaps, hooks): glm5 / dsv4 only load this way
            from pathlib import Path as _P

            from mlx_lm.utils import load_tokenizer

            from yunshu_engine.engine import Engine

            model = Engine(str(path))._load_vision_model(_P(path))
            processor = load_tokenizer(_P(path))
        except Exception as eng_exc:
            from mlx_lm.utils import load as lm_load

            try:  # text-only checkpoints load through mlx_lm (the engine's text_mode)
                model, processor = lm_load(str(path))
            except Exception as lm_exc:
                raise RuntimeError(
                    f"mlx_vlm: {vlm_exc!r}; engine: {eng_exc!r}; mlx_lm: {lm_exc!r}"
                ) from lm_exc
    tokenizer = getattr(processor, "tokenizer", processor)
    if not hasattr(model, "language_model"):
        model.language_model = model  # the engine's text mode drives the lm itself
    spec = registry.is_spec_model_type(config.get("model_type"))
    serving_kernels.install(
        model,
        config,
        drafter=None,
        draft_kind="",
        spec_family=bool(spec),
        model_path=str(path),
        tokenizer=tokenizer,
        hooks=hooks,
    )
    return model


def _logits(out):
    return getattr(out, "logits", out)


def _digest(model) -> str:
    import mlx.core as mx
    import numpy as np

    lm = model.language_model
    mx.random.seed(3)
    prompt = mx.random.randint(0, 200, (1, 24))
    if hasattr(lm, "make_cache"):
        cache = lm.make_cache()
    else:
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(lm)
    h = hashlib.sha256()
    out = _logits(lm(prompt, cache=cache))
    mx.eval(out)
    h.update(np.array(out[0, -1].astype(mx.float32)).tobytes())
    tok = mx.argmax(out[:, -1], axis=-1, keepdims=True)
    for _ in range(6):
        out = _logits(lm(tok, cache=cache))
        mx.eval(out)
        h.update(np.array(out[0, -1].astype(mx.float32)).tobytes())
        tok = mx.argmax(out[:, -1], axis=-1, keepdims=True)
    return h.hexdigest()[:16]


def _scoped_digest(name: str, model) -> str:
    from yunshu_engine.arch import registry
    from yunshu_engine.kernels import scope

    config = json.loads((TINY / name / "config.json").read_text())
    with scope.family_scope(
        registry.load_hooks(config).family
    ):  # the engine's forwards run in its scope
        return _digest(model)


def child(b: str, after: str | None, mode: str = "early") -> int:
    """mode: ``early`` A loads before B (B's digest); ``late`` B loads first, A loads after (the served order of a
    second model); ``fwd`` as late, and A runs a forward before B's digest (a served request on A between B's)."""
    if after is not None and mode == "early":
        _engage(after)
    model = _engage(b)
    if after is not None and mode in ("late", "fwd"):
        other = _engage(after)
        if mode == "fwd":
            _scoped_digest(after, other)
    print("DIGEST " + _scoped_digest(b, model), flush=True)
    return 0


def _run_cell(b: str, a: str | None, mode: str = "early") -> str | None:
    cmd = [sys.executable, __file__, "child", b] + (["--after", a, mode] if a else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("DIGEST ")), None
    )
    digest = line.split()[1] if proc.returncode == 0 and line else None
    print(
        f"{b} after {a} [{mode}]: {digest}"
        + ("" if digest else " :: " + proc.stderr[-300:]),
        flush=True,
    )
    return digest


def matrix(out_path: str) -> int:
    present = [f for f in (*REQUIRED, *OPTIONAL) if (TINY / f / "config.json").exists()]
    digests: dict[tuple[str, str | None], str | None] = {}
    for i, b in enumerate(present):
        digests[(b, None)] = _run_cell(b, None)
        if i == 0 and digests[(b, None)] is None:
            return 1  # the first cell is the pilot: fail at once
    loadable = [f for f in present if digests[(f, None)] is not None]
    skipped = [f for f in present if f not in loadable]
    modes = [
        m for m in os.environ.get("ISOLATION_MODES", "early,late,fwd").split(",") if m
    ]
    for b, a in cells(loadable):
        if a is not None:
            ds = {m: _run_cell(b, a, m) for m in modes}
            # a cell is clean only when every order equals B alone; the first differing order is the one reported
            digests[(b, a)] = next(
                (d for d in ds.values() if d != digests[(b, None)]), digests[(b, None)]
            )
    result = judge({k: v for k, v in digests.items() if k[0] in loadable}, REQUIRED)
    result["skipped_unloadable"] = skipped
    Path(out_path).write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "matrix":
        sys.exit(matrix(sys.argv[2].removeprefix("--out=")))
    sys.exit(
        child(
            sys.argv[2],
            sys.argv[4] if len(sys.argv) > 4 else None,
            sys.argv[5] if len(sys.argv) > 5 else "early",
        )
    )
