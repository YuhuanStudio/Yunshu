"""Which models a change can affect: the GPU gates run only on those (fail closed to every model when a path is not understood).

A changed path is one of
* NON-SERVING: documentation, tests, scripts, the verify tool, the gateway, console, CLI, client, the frontend, CI files. Nothing
  there changes a Metal dispatch or a decoded token of the engine, so no model's refequiv / A-B is needed for it (the gateway still
  needs its real-server cells; ``needs_server_cells`` says so);
* FAMILY: ``python/yunshu_engine/arch/<family>/...`` affects the catalog models of that family only;
* anything else under ``python/yunshu_engine`` (the engine, round driver, kernels, blocks, settings, caches), the lock file, the
  build files or an unknown path: ALL models.
The family tables below are data: add a row when a directory under ``arch/`` gets its own models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

NON_SERVING_PREFIXES = (
    "docs/",
    "tests/",
    "scripts/",
    "python/yunshu_verify/",
    "python/yunshu_console/",
    "python/yunshu_cli/",
    "python/yunshu_client/",
    "frontend/",
    ".github/",
    "examples/",
)
NON_SERVING_SUFFIXES = (".md", ".txt", ".rst")
GATEWAY_PREFIX = "python/yunshu_gateway/"
ARCH_PREFIX = "python/yunshu_engine/arch/"

# arch/<dir> -> the catalog models whose engine path runs through that directory's code ("*" is added by the caller for a dir it does not know)
ARCH_MODELS: dict[str, tuple[str, ...]] = {
    "qwen35": ("qwen3.8-27b-oq4e-mtp", "qwen3.5-9b-mlx-4bit"),
    "qwen4": ("qwen3.8-flash-next-oq2.5e-mtp",),
    "gemma": ("gemma-4-e4b-it-bf16",),
    "glm": ("glm-5.3",),
    "deepseek": (),
    "cohere": (),
    "internvl": (),
}


@dataclass
class Impact:
    models: set[str] = field(default_factory=set)
    everything: bool = False
    needs_server_cells: bool = False
    reasons: list[str] = field(default_factory=list)

    def affects(self, model_id: str) -> bool:
        return self.everything or model_id in self.models

    def describe(self) -> str:
        who = (
            "every model"
            if self.everything
            else (", ".join(sorted(self.models)) or "no model")
        )
        return f"{who}: " + "; ".join(self.reasons[:4])


def classify(names: list[str] | None) -> Impact:
    """The impact of the changed paths (``None``: the diff is unknown, so everything)."""
    imp = Impact()
    if not names:
        imp.everything = True
        imp.reasons.append("no diff available (fail closed)")
        return imp
    for n in names:
        if n.endswith(NON_SERVING_SUFFIXES) or n.startswith(NON_SERVING_PREFIXES):
            continue
        if n.startswith(GATEWAY_PREFIX):
            imp.needs_server_cells = True
            continue
        if n.startswith(ARCH_PREFIX):
            parts = n[len(ARCH_PREFIX) :].split("/")
            fam = parts[0]
            if len(parts) > 1 and fam in ARCH_MODELS:
                imp.models.update(ARCH_MODELS[fam])
                imp.reasons.append(f"{n}: family {fam}")
                continue
        imp.everything = True
        imp.reasons.append(f"{n}: engine / unknown path (fail closed)")
    if not imp.everything and not imp.models:
        imp.reasons.append("only non-serving paths changed")
    return imp


def changed_paths(base: str, cand: str) -> list[str] | None:
    """Paths changed between two commits (None for a checkout directory or a failed git call)."""
    from .refactorgate import _git_diff_names

    return _git_diff_names(base, cand)
