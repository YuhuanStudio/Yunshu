"""MS-019: the runner builder lives beside the runner (runner_build.py), not in engine.py; mlx-free source pins."""

from __future__ import annotations

import ast
import pathlib

from yunshu_engine import runner_build

ENGINE = pathlib.Path(runner_build.__file__).parent


def _defs(path: str) -> set[str]:
    tree = ast.parse((ENGINE / path).read_text())
    return {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def test_engine_py_has_no_runner_builder_or_its_helpers():
    names = _defs("engine.py")
    assert not names & {
        "_build_batch_runner",
        "build_batch_runner",
        "apc_prefill_stride",
        "generic_draft_mode",
        "_prefill_step",
        "_max_draft",
        "_round_prefill_chunk",
        "note_missing_mtp_head",
    }


def test_the_load_path_builds_the_runner_through_the_module():
    src = (ENGINE / "engine_load.py").read_text()
    assert "runner_build.build_batch_runner(self, str(model_path))" in src
    assert "_build_batch_runner" not in src


def test_the_builder_keeps_the_engines_log_channel_and_takes_the_engine_as_an_argument():
    assert runner_build.logger.name == "yunshu_engine.engine"
    tree = ast.parse((ENGINE / "runner_build.py").read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_batch_runner"
    )
    assert [a.arg for a in fn.args.args] == ["eng", "model_path"]
    assert not any(isinstance(n, ast.Name) and n.id == "self" for n in ast.walk(fn))
