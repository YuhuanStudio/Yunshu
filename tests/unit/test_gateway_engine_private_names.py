"""The gateway reaches the engine through its public surface: no ``from yunshu_engine.x import _private`` and no
``engine._private`` attribute reads in python/yunshu_gateway. The allowlist is the list of known offenders; it may
only shrink (an entry that no longer offends fails the test, so it is deleted with the fix)."""

from __future__ import annotations

import ast
from pathlib import Path

GATEWAY = Path(__file__).resolve().parents[2] / "python" / "yunshu_gateway"
ENGINE_NAMES = {"engine", "eng", "Engine", "executor"}

# (gateway file, kind, name) -> owner of the fix: make the engine name public, or add an engine method
KNOWN = {
    (
        "middleware/request_logging.py",
        "import",
        "yunshu_engine.memory_admission._sysctl_bytes",
    ),
    (
        "realtime/session_config.py",
        "import",
        "yunshu_engine.omni_engine._OMNI_SPEAKERS",
    ),
    (
        "realtime/session_config.py",
        "import",
        "yunshu_engine.omni_engine._VOICE_ALIASES",
    ),
    ("routers/omni.py", "import", "yunshu_engine.omni_engine._VOICE_ALIASES"),
    (
        "routers/yunshu/model_ops.py",
        "import",
        "yunshu_engine.model_manager._MODEL_TYPE_REMAP",
    ),
    ("sampling_defaults.py", "import", "yunshu_engine.sampling_defaults._CACHE"),
    ("sampling_defaults.py", "import", "yunshu_engine.sampling_defaults._GC_KEYS"),
    ("model_guards.py", "attr", "engine._embedding_only"),
    ("registry.py", "attr", "engine._running"),
    ("routers/chat.py", "attr", "engine._format_prompt"),
    ("routers/embeddings.py", "attr", "engine._get_hidden_size"),
    ("routers/responses.py", "attr", "engine._tokenizer"),
    ("routers/tokenize.py", "attr", "Engine._normalize_vlm_tool_calls"),
    ("routers/tokenize.py", "attr", "eng._template_messages"),
    ("realtime/session.py", "attr", "executor._accepts_language"),
    ("realtime/session.py", "attr", "executor._run_on_mlx"),
}


def _offenders() -> set[tuple[str, str, str]]:
    found = set()
    for path in GATEWAY.rglob("*.py"):
        rel = path.relative_to(GATEWAY).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.split(".")[0] == "yunshu_engine"
            ):
                for alias in node.names:
                    if alias.name.startswith("_") or any(
                        p.startswith("_") for p in node.module.split(".")[1:]
                    ):
                        found.add((rel, "import", f"{node.module}.{alias.name}"))
            elif (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and not node.attr.startswith("__")
                and isinstance(node.value, ast.Name)
                and node.value.id in ENGINE_NAMES
            ):
                found.add((rel, "attr", f"{node.value.id}.{node.attr}"))
    return found


def test_gateway_uses_no_new_engine_private_names():
    new = _offenders() - KNOWN
    assert not new, (
        f"gateway reaches an engine private name (make it public or add an engine method): {sorted(new)}"
    )


def test_known_offender_list_only_shrinks():
    fixed = KNOWN - _offenders()
    assert not fixed, f"fixed: delete from KNOWN: {sorted(fixed)}"
