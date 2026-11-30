"""Binding census: which plan reasons keep an architecture's layers off the blocks, over every buildable tiny type.

``python -m tests.support.zeroadapt_binding_census run [TYPE ...]`` builds each type's census tiny checkpoint (tests.support.zeroadapt_census.build),
loads its language model on the CPU, builds the layer plan and binds the generic layer's blocks (``bind_plan``), one process per type. Each
type prints one ``BIND type {json}`` line: the plan's unsupported reasons (attention / mlp / kv, with the layer count) and the bind fallbacks
(plan_bind_refused / plan_bind_failed). ``table FILE...`` aggregates the lines into reason -> architectures (largest first).

No server, no generation: it answers "which structure does no block compute", not "is the output right" (that is the census reference cell)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

_NUM = re.compile(r"\d+")


def normalize(reason: str) -> str:
    """The reason without layer indices and sizes, so the same cause counts once across architectures."""
    return _NUM.sub("N", reason).strip()


def language_model_only(model_type: str):
    """(language model, None) of a multimodal type built from its tiny text config alone (no vision tower, no checkpoint), else (None, why)."""
    import importlib

    from tests.support import zeroadapt_census as census

    try:
        cls, cfg = census.tiny_vlm_config(model_type)
        cfg.setdefault("vision_config", {})
        from mlx_vlm.utils import update_module_configs

        mod = importlib.import_module(f"mlx_vlm.models.{model_type}")
        model_config = update_module_configs(cls.from_dict(cfg), mod, cfg, ["text", "audio"])
        text = getattr(model_config, "text_config", None)
        language = importlib.import_module(f"mlx_vlm.models.{model_type}.language")
        klass = getattr(mod, "LanguageModel", None) or getattr(language, "LanguageModel", None)
        if text is None or klass is None:
            return None, "no text_config / LanguageModel to build alone"
        import inspect

        required = [p for p in inspect.signature(klass.__init__).parameters.values() if p.default is p.empty][1:]
        lm = klass(text, model_config) if len(required) >= 2 else klass(text)
    except Exception as exc:  # noqa: BLE001 - a type that cannot be built here is reported, not fatal
        return None, f"language model alone: {exc!r}"[:160]
    return lm, None


def one(model_type: str) -> dict:
    import mlx.core as mx

    from tests.support import zeroadapt_census as census

    mx.set_default_device(mx.cpu)
    from tests.support.zeroadapt_reference import _device_info_for_cpu

    _device_info_for_cpu(mx)
    from mlx_vlm import load

    from yunshu_engine import fallbacks
    from yunshu_engine.arch import plan_build
    from yunshu_engine.arch.generic.adapter import ADAPTER
    from yunshu_engine.blocks.bind import bind_plan
    from yunshu_engine.blocks.decoder import decoder_layers
    from yunshu_engine.round_driver.layer import language_model

    with tempfile.TemporaryDirectory(prefix=f"bindcensus-{model_type}-") as d:
        out = Path(d) / model_type
        why = census.build(model_type, out)
        if why is None:
            model, _ = load(str(out))
            lm = language_model(model)
        elif "needs the image census" in why:
            # a multimodal type the text census cannot save: the plan is a property of the language model alone, built without a checkpoint
            lm, why = language_model_only(model_type)
            if lm is None:
                return {"status": "skip", "why": why[:160]}
        else:
            return {"status": "skip", "why": why[:160]}
        cfg = dict(plan_build.text_config(lm))
        # the tiny config comes from the dataclass defaults, which have no hidden_act (mlx-lm's ModelArgs omit it); a real checkpoint's config.json
        # names it and the engine merges it in (plan_build._CHECKPOINT_KEYS). SiLU is what most gated MLPs name; a module that runs another
        # activation is refused by the bind self-check, which this census then counts.
        cfg.setdefault("hidden_act", "silu")
        layers = decoder_layers(lm)
        # the activation a real config names is not in the tiny one: the first candidate whose dense MLP reproduces the module (the bind self-check
        # decides, as it does at load), else SiLU
        fallbacks.reset()
        chosen = "silu"
        for candidate in ("silu", "gelu_pytorch_tanh", "gelu", "gelu_new", "relu"):
            cfg["hidden_act"] = candidate
            fallbacks.reset()
            trial = plan_build.build_plan(lm, cfg)
            bind_plan(layers, trial, cfg, ADAPTER.binds)
            if not any(k.startswith("plan_bind_refused") or k.startswith("plan_bind_failed") for k in fallbacks.counts()):
                chosen = candidate
                break
        cfg["hidden_act"] = chosen
        plan = plan_build.build_plan(lm, cfg)
        reasons: dict[str, int] = defaultdict(int)
        kinds: dict[str, int] = defaultdict(int)
        for spec in plan.layers:
            for name, choice in spec.blocks():
                kinds[f"{name}:{choice.kind}"] += 1
                if choice.unsupported:
                    reasons[f"{name}: {normalize(choice.unsupported)}"] += 1
        fallbacks.reset()
        bound = bind_plan(layers, plan, cfg, ADAPTER.binds)
        counts = fallbacks.counts()
        bind = {
            k: {"count": v["count"], "first": normalize(v["first"])}
            for k, v in counts.items()
            if k.startswith("plan_bind")
        }
        from yunshu_engine.round_driver import dense

        vlm_why = dense.vlm_text_stack_refusal(lm)
        dense_why = dense.why_not(lm)
        return {
            "status": "ok",
            "hidden_act": chosen,
            "dense": "engaged" if not dense_why else normalize(dense_why)[:140],
            "dense_vlm_text_stack": "ok" if not vlm_why else normalize(vlm_why)[:140],
            "layers": len(plan.layers),
            "kinds": dict(kinds),
            "unsupported": dict(reasons),
            "bound": bound.engaged(),
            "bind": bind,
        }


def isolated(model_type: str, timeout: int = 300) -> dict:
    repo = Path(__file__).resolve().parents[2]
    try:
        run = subprocess.run(
            [sys.executable, "-m", "tests.support.zeroadapt_binding_census", "one", model_type],
            capture_output=True, text=True, timeout=timeout, cwd=repo,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    for line in run.stdout.splitlines():
        if line.startswith(f"BIND {model_type} "):
            return json.loads(line.split(" ", 2)[2])
    return {"status": "crash", "why": f"rc={run.returncode} {run.stderr[-200:]}"}


def table(rows: dict[str, dict]) -> list[tuple[str, int, list[str]]]:
    """(reason, architecture count, architectures) for every plan_unsupported reason and bind fallback, largest first."""
    by_reason: dict[str, set[str]] = defaultdict(set)
    for arch, row in rows.items():
        if row.get("status") != "ok":
            continue
        for reason in row.get("unsupported", {}):
            by_reason[f"plan_unsupported {reason}"].add(arch)
        for kind, info in row.get("bind", {}).items():
            by_reason[f"{kind}: {info['first']}"].add(arch)
    return sorted(((r, len(a), sorted(a)) for r, a in by_reason.items()), key=lambda x: (-x[1], x[0]))


def main(argv: list[str]) -> int:
    if argv[:1] == ["one"]:
        print(f"BIND {argv[1]} " + json.dumps(one(argv[1])), flush=True)
        return 0
    if argv[:1] == ["run"]:
        from tests.support import zeroadapt_census as census

        for t in argv[1:] or census.vlm_types():
            print(f"BIND {t} " + json.dumps(isolated(t)), flush=True)
        return 0
    if argv[:1] == ["table"]:
        rows = {}
        for f in argv[1:]:
            for line in Path(f).read_text().splitlines():
                if line.startswith("BIND "):
                    _, t, payload = line.split(" ", 2)
                    try:
                        rows[t] = json.loads(payload)
                    except ValueError:  # a line cut by another writer: that type is missing from the table, say so
                        print(f"unreadable line for {t}", file=sys.stderr)
        status: dict[str, int] = defaultdict(int)
        for r in rows.values():
            status[r.get("status", "?")] += 1
        print("types:", dict(status))
        for reason, n, archs in table(rows):
            print(f"{n:3d}  {reason}\n       {' '.join(archs)}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
