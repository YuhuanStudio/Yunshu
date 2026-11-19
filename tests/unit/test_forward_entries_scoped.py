"""Every path that runs a model forward does so inside the family scope (two or more families may be registered).

Static: the engine / runner / round driver sources reach the MLX thread only through ``self._executor`` (a ScopedExecutor),
hand the runner that executor, and start no thread or pool that could run a forward unscoped. Dynamic: with two families
holding state, a job on the engine executor sees its own family and an unscoped lookup still raises."""

import ast
import concurrent.futures
import pathlib

import pytest

from yunshu_engine.kernels import scope

ENGINE = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"
FORWARD_FILES = [
    "vlm_engine.py",
    "vlm_batch_runner.py",
    *sorted(p.name for p in (ENGINE / "round_driver").glob("*.py")),
]
# run_in_executor first arguments that never touch the model: None = default pool (file IO, ffmpeg, SSD writes),
# runner consumers only wait for tokens (the batch runner's own MLX work is submitted on the scoped executor)
SAFE_FIRST_ARGS = {"None", "self._executor", "self._runner_consumers()"}


def _src(name):
    path = ENGINE / name if "/" not in name else ENGINE / name
    if not path.exists():
        path = ENGINE / "round_driver" / name
    return path.read_text()


def _calls(tree, attr):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == attr
        ):
            yield node


@pytest.mark.parametrize("name", ["vlm_engine.py", "vlm_batch_runner.py"])
def test_run_in_executor_targets_are_scoped_or_model_free(name):
    tree = ast.parse(_src(name))
    for call in _calls(tree, "run_in_executor"):
        first = ast.unparse(call.args[0])
        assert first in SAFE_FIRST_ARGS, (
            f"{name}:{call.lineno} run_in_executor({first}) may run a forward unscoped"
        )


def test_no_forward_file_takes_the_raw_mlx_executor_or_starts_threads():
    for name in FORWARD_FILES:
        tree = ast.parse(_src(name))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if fn.endswith("get_mlx_executor"):
                    assert name == "vlm_engine.py", (
                        f"{name}:{node.lineno} raw MLX executor"
                    )
                if (
                    fn.endswith(("threading.Thread", "Thread"))
                    and name != "vlm_batch_runner.py"
                ):
                    raise AssertionError(
                        f"{name}:{node.lineno} starts a thread outside the scope"
                    )
                if fn.endswith("ThreadPoolExecutor"):
                    assert name in ("vlm_engine.py", "vlm_batch_runner.py"), (
                        f"{name}:{node.lineno} pool"
                    )


def test_the_batch_runner_is_built_with_the_scoped_executor():
    tree = ast.parse(_src("vlm_engine.py"))
    seen = 0
    for call in ast.walk(tree):
        if isinstance(call, ast.Call):
            for kw in call.keywords:
                if kw.arg == "executor":
                    assert ast.unparse(kw.value) == "self._executor", (
                        f"vlm_engine.py:{call.lineno}"
                    )
                    seen += 1
    assert seen >= 2


def test_the_runner_thread_pools_do_no_model_work():
    # the runner's pools (key pool, consumer threads) run host work only; every _drive_slice goes through its executor
    src = _src("vlm_batch_runner.py")
    assert "self._executor.submit(self._drive_slice)" in src


def test_two_families_each_see_their_own_scope_on_the_engine_executor():
    scope.reset()
    try:
        scope.set_state("qwen35", split=True)
        scope.set_state("qwen4", split=False)
        inner = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            a = scope.ScopedExecutor(inner, "qwen35")
            b = scope.ScopedExecutor(inner, "qwen4")
            assert a.submit(scope.lookup, "split").result() is True
            assert b.submit(scope.lookup, "split").result() is False
            with pytest.raises(scope.ScopeError):
                inner.submit(scope.lookup, "split").result()
        finally:
            inner.shutdown()
    finally:
        scope.reset()
