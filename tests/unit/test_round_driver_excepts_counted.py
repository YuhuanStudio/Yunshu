"""Every swallowed ``except Exception`` in the round driver and the batch runner that changes behaviour is counted.

A handler passes when it re-raises, fails the request (``_emit`` / ``_fail_all``), counts (``fallbacks.record`` /
``engagement.count`` / the runner's cleanup counter) or is on ``HARMLESS`` (telemetry or a probe whose answer is a
plain "no"). A new silent handler fails this test: count it, or list it here with the reason.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
FILES = ("round_driver/driver.py", "batch_runner.py")
# ``_row_broke`` records the fallback and the row ends with that error (``_fault_row``)
# ``recover`` records the fallback and raises what is no device failure (round_driver/recovery.py)
COUNTERS = {"record", "count", "_fail_all", "_emit", "_row_broke", "recover"}
# (file, enclosing function): handlers that only lose telemetry or answer a probe
HARMLESS = {
    ("batch_runner.py", "_record_itl"): "an ITL sample is lost",
    ("batch_runner.py", "_mem_state"): "a log line says n/a",
    ("batch_runner.py", "_cleanup_step"): "counted in finish_cleanup_failures",
    ("batch_runner.py", "_note_driver_prefill"): "prefill progress telemetry only",
    ("round_driver/driver.py", "__init__"): "a model without media tokens",
}


def _handlers(path: str):
    tree = ast.parse((ROOT / path).read_text())
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.ExceptHandler) and (
                node.type is not None and "Exception" in ast.unparse(node.type)
            ):
                yield fn.name, node


def _counts(handler: ast.ExceptHandler) -> bool:
    for n in ast.walk(handler):
        if isinstance(n, ast.Raise):
            return True
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in COUNTERS:
                return True
    return False


def test_harmless_list_names_real_handlers():
    live = {(p, fn) for p in FILES for fn, _ in _handlers(p)}
    assert set(HARMLESS) <= live, set(HARMLESS) - live


def test_every_swallowed_exception_is_counted_or_declared():
    bad = []
    for path in FILES:
        for fn, h in _handlers(path):
            if not _counts(h) and (path, fn) not in HARMLESS:
                bad.append(f"{path}:{h.lineno} in {fn}")
    assert not bad, "uncounted except Exception: " + ", ".join(bad)
