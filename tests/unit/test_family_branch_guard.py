"""No new family / model_type branch in the round driver outside the layer registry (modularization v2).

The family-specific code lives in ``round_driver/layer.py`` (the adapter registry) and in the family modules it
composes. Every other round-driver module and ``vlm_batch_runner.py`` stays family-free: it asks the layer. This
test finds code-level family references (identifiers, imports, non-docstring string constants) and compares them
with an allowlist. The allowlist may only shrink: a new reference fails, a removed one fails too until the
entry is deleted (so the list always matches the code).
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
# the adapter registry and the family modules it composes: family names are their job
FAMILY_MODULES = {
    "layer.py",
    "flashnext.py",
    "flashnext_dflash.py",
    "forward.py",
    "generic.py",
}
FAMILY = re.compile(
    r"model_type|is_flash_next|is_qwen4|qwen4|_SPEC_MODEL_TYPES|gemma|qwen3_5|flashnext|flash_next",
    re.IGNORECASE,
)

# (file, reference) -> (count, reason). Delete an entry when its code moves behind the layer.
ALLOW: dict[tuple[str, str], tuple[int, str]] = {
    ("batch.py", "mlx_vlm.models.qwen3_5"): (
        1,
        "packed slot buffers read the Qwen3.5 GDN class; moves with the DecodeSet adapter",
    ),
    ("dflash.py", "mlx_vlm.models.qwen3_5"): (
        1,
        "DFlash batch is the Qwen3.5 verify; moves with the drafter adapter",
    ),
    ("verify.py", "mlx_vlm.models.qwen3_5"): (
        1,
        "row-invariant verify patches Qwen3.5 modules; Qwen4 twin below",
    ),
    ("verify.py", "qwen4_family"): (
        1,
        "Qwen4 verify module lookup; moves behind the layer's verify hook",
    ),
    ("verify.py", "qwen4_first_module"): (2, "same"),
    ("verify.py", "Qwen4ExpBatchInvariantForward"): (4, "same"),
    ("draftlm.py", "gemma4-assistant"): (
        2,
        "draft-LM mode name; becomes the proposer adapter's name",
    ),
    ("draftlm.py", "gemma4_assistant"): (
        1,
        "proposer module; becomes a proposer adapter entry",
    ),
    ("draftlm.py", "Gemma4AssistantProposer"): (2, "same"),
    ("driver.py", "flashnext"): (
        2,
        "default layer when none is passed; the engine always passes one (dense line removes it)",
    ),
    ("driver.py", "FlashNextLayer"): (2, "same"),
    ("driver.py", "is_flash_next"): (1, "same"),
    ("vlm_batch_runner.py", "flashnext"): (
        3,
        "Flash-Next head-KV APC pair (decode_caches); becomes a layer hook",
    ),
    ("vlm_batch_runner.py", "gemma4-assistant"): (
        1,
        "spec_mode name of the proposer adapter",
    ),
}


def _scan(path: Path) -> Counter[str]:
    tree = ast.parse(path.read_text())
    docs: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
            ):
                docs.add(id(body[0].value))
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docs
            and " " not in node.value  # log text is not a branch
        ):
            names.append(node.value)
        for n in names:
            if FAMILY.search(n):
                found[n] += 1
    return found


def _files() -> list[Path]:
    rd = ROOT / "round_driver"
    out = [p for p in sorted(rd.glob("*.py")) if p.name not in FAMILY_MODULES]
    out.append(ROOT / "vlm_batch_runner.py")
    return out


def test_family_references_outside_the_registry_only_shrink() -> None:
    actual: dict[tuple[str, str], int] = {}
    for p in _files():
        for ref, n in _scan(p).items():
            actual[(p.name, ref)] = n
    allowed = {k: v[0] for k, v in ALLOW.items()}
    new = {k: n for k, n in actual.items() if n > allowed.get(k, 0)}
    stale = {k: n for k, n in allowed.items() if actual.get(k, 0) < n}
    assert not new, (
        "new family branch outside round_driver/layer.py (route it through the layer/adapter, or allowlist with a reason): "
        f"{new}"
    )
    assert not stale, (
        f"allowlist entries no longer in the code (delete or lower them): {stale}"
    )
