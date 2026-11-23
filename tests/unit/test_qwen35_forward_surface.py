"""PU-4: arch/qwen35/forward.py holds the symbols serving uses and no packed ``forward()`` (it had no serving caller;
serving prefill is ``lane_forward`` over the model's own decoder). Source facts, no MLX import."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORWARD = ROOT / "python/yunshu_engine/arch/qwen35/forward.py"


def _top_level_names() -> set[str]:
    names: set[str] = set()
    for n in ast.parse(FORWARD.read_text()).body:
        if isinstance(n, ast.FunctionDef | ast.ClassDef):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names.update(t.id for t in n.targets if isinstance(t, ast.Name))
    return names


def test_the_packed_forward_and_its_helpers_are_gone():
    gone = {
        "forward",
        "_attention_mix",
        "_mlp",
        "_slices",
        "_tick",
        "PROFILE",
        "_T",
        "EVAL_EVERY",
    }
    assert not gone & _top_level_names()


def test_the_serving_symbols_stay():
    assert {"supports", "lane_forward", "logits", "_gdn_mix"} <= _top_level_names()


def test_no_module_script_or_test_imports_the_deleted_forward():
    deleted = {"forward", "PROFILE", "_attention_mix", "_mlp"}
    for base in ("python", "scripts", "tests"):
        for path in (ROOT / base).rglob("*.py"):
            if path == Path(__file__):
                continue
            for n in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(n, ast.ImportFrom)
                    and n.module == "yunshu_engine.arch.qwen35.forward"
                ):
                    bad = deleted & {a.name for a in n.names}
                    assert not bad, f"{path} imports {sorted(bad)}"
