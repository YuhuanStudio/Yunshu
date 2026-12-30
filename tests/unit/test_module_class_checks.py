"""A check of a module's class goes through ``blocks.owned.unbound_class``: a loaded model's modules may carry method
tables of their own (SPEC-170), so ``type(module) is X`` says no to a module that is an X, and the kernel behind the check is
silently not used (Qwen4 ran at 98 instead of 118 tok/s). Exact-type checks of caches and plain values stay, listed here."""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"

# compared-to classes whose instances never get a method table: caches, containers, scalars, our own value objects
PLAIN = {
    "ArraysCache",
    "BatchKVCache",
    "BatchRotatingKVCache",
    "CacheList",
    "KVCache",
    "PackedLogprob",
    "ToolCallProcessor",
    "dict",
    "float",
    "int",
    "list",
    "tuple",
    "ql.QSAKVCache",
    "jinja2.exceptions.TemplateError",
    "normalizers.NFC",
    "processors.ByteLevel",
    "processors.TemplateProcessing",
}
# (file, expression) of the other checks that are not of a module
OTHER = {
    ("apc_cache_check.py", "type(tmpl).__name__ != name"),  # a cache template
    ("apc_manager.py", "type(c) in _extra_defer_types()"),
    ("apc_manager.py", "type(c) not in _extra_defer_types()"),
    ("apc_manager.py", "type(c) in qsa"),
    ("apc_manager.py", "type(mine) not in qsa"),
    ("apc_manager.py", "type(theirs) is not type(mine)"),
    ("apc_manager.py", "type(entry) in probed"),
    ("apc_warm.py", "type(c).__name__ == 'KVCache'"),
    ("batch_runner.py", "type(c) in kv"),
    (
        "kernels/attn_prefill.py",
        "type(cache).__name__ not in ('KVCache', 'BatchKVCache')",
    ),
    ("kernels/sdpa_chunk.py", "'TurboQuant' in type(cache).__name__"),
    ("tokenizer_prefix.py", "type(raw) not in registry.tokenizer_fence_classes()"),
    # every projection of every step: the verifier's own class answers without a call, the rule answers the rest
    ("kernels/omlx/verify_linear.py", "type(self) is cls"),
    ("kernels/omlx/verify_linear.py", "type(self) is not cls"),
    # asked every step; a method table keeps its class's name, so the name needs no unbinding
    ("arch/qwen4/kernels/omlx_decode.py", "type(shared).__name__ != 'Qwen3_5MLP'"),
    # the class swaps' own bookkeeping
    ("blocks/owned.py", "type(m) is not original()"),
    ("blocks/owned.py", "type(module) is not original_class"),
    ("blocks/owned.py", "cls is not type(module)"),
}


def _is_type_of(node: ast.expr) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("__name__", "__qualname__"):
        node = node.value
    if isinstance(node, ast.Attribute) and node.attr == "__class__":
        return True
    return (
        isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "type"
        and len(node.args) == 1
    )


def _bare_checks() -> list[tuple[str, int, str]]:
    found = []
    for file in sorted(ENGINE.rglob("*.py")):
        name = file.relative_to(ENGINE).as_posix()
        for node in ast.walk(ast.parse(file.read_text())):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            if not any(_is_type_of(s) for s in sides):
                continue
            others = [s for s in sides if not _is_type_of(s)]
            named = [
                ast.unparse(e)
                for s in others
                for e in (s.elts if isinstance(s, ast.Tuple) else [s])
            ]
            if named and set(named) <= PLAIN:
                continue
            if (name, ast.unparse(node)) not in OTHER:
                found.append((name, node.lineno, ast.unparse(node)))
    return found


def test_no_module_is_checked_by_its_exact_class():
    assert not _bare_checks(), "use blocks.owned.unbound_class(type(module))"


def test_the_rule_sees_a_bare_check_by_identity_and_by_name():
    for source in (
        "type(m) is nn.Linear",
        "type(m).__name__ == 'RMSNorm'",
        "m.__class__ is Linear",
    ):
        node = ast.parse(source).body[0].value
        assert any(_is_type_of(s) for s in [node.left, *node.comparators]), source
    node = ast.parse("unbound_class(type(m)) is nn.Linear").body[0].value
    assert not any(_is_type_of(s) for s in [node.left, *node.comparators])
