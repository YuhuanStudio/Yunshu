"""What the capture key does not read must not exist in a form that changes numbers.

The key follows names inside one module and keeps only imports of its module-level code. These two tests keep both true."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts/kldcap"
sys.path.insert(0, str(ROOT / "scripts"))

from kldcap import qidentity  # noqa: E402

MODULES = [
    "qplan",
    "qask",
    "qbusy",
    "qhand",
    "qlong",
    "qhooks",
    "qrun",
    "capture",
    "exactgdn",
    "teacher",
    "teacher_long",
    "qneutral",
]


def _tree(name):
    return ast.parse((HERE / f"{name}.py").read_bytes())


def test_every_capture_helper_used_from_another_module_is_in_the_key():
    used = set()
    for name in MODULES:
        for node in ast.walk(_tree(name)):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in {"capture", "cap"}
            ):
                used.add(node.attr)
    assert used, "the helpers are no longer reached as capture.X: this test is blind"
    assert used <= set(qidentity.CAPTURE_ROOTS["capture"])


def test_no_module_level_statement_escapes_the_key():
    for name in MODULES:
        for node in _tree(name).body:
            if isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Assign,
                    ast.AnnAssign,
                ),
            ):
                continue
            text = ast.unparse(node)
            assert (
                (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                or text.startswith("if __name__ ==")
                or text.startswith("_hermetic_sys.path.")
            ), (
                f"{name}.py:{node.lineno} runs at import and no key reads it: {text[:80]}"
            )
