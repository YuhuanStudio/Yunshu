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


def test_every_submit_in_the_forward_files_is_on_the_scoped_executor_or_host_work():
    """GPU work reaches the MLX thread only through the ScopedExecutor: each ``.submit`` receiver is the engine / runner
    executor, the media-key pool (host hashing) or the engine's own state object, and every local ``executor`` is the runner's."""
    allowed = {"self._executor", "executor", "pool", "state"}
    for name in FORWARD_FILES:
        tree = ast.parse(_src(name))
        for call in _calls(tree, "submit"):
            receiver = ast.unparse(call.func.value)
            assert receiver in allowed, (
                f"{name}:{call.lineno} {receiver}.submit may run a forward unscoped"
            )
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "executor" for t in node.targets
            ):
                assert "_executor" in ast.unparse(node.value), f"{name}:{node.lineno}"


def test_the_runner_build_and_warm_up_run_inside_the_load_scope():
    """``_build_batch_runner`` (it warms the family kernels) is called only from ``_finish_vlm_load``, and that only from
    ``_load_impl`` or ``_load_text_checkpoint`` (itself called only from ``_load_impl``), which ``load`` runs in the family scope; the warm-up prefill goes through the runner and so through
    the scoped executor."""
    tree = ast.parse(_src("vlm_engine.py"))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for call in ast.walk(fn):
                if (
                    isinstance(call, ast.Call)
                    and ast.unparse(call.func) == "self._build_batch_runner"
                ):
                    assert fn.name == "_finish_vlm_load", f"{fn.name}:{call.lineno}"
                if (
                    isinstance(call, ast.Call)
                    and ast.unparse(call.func) == "self._finish_vlm_load"
                ):
                    assert fn.name in ("_load_impl", "_load_text_checkpoint"), (
                        f"{fn.name}:{call.lineno}"
                    )
                if (
                    isinstance(call, ast.Call)
                    and ast.unparse(call.func) == "self._load_text_checkpoint"
                ):
                    assert fn.name == "_load_impl", f"{fn.name}:{call.lineno}"
    load = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load"
    )
    assert "family_scope" in ast.unparse(load) and "_load_impl" in ast.unparse(load)


def test_a_b_a_family_switch_gives_each_forward_its_own_switch_values():
    """Jobs A, B, A on one executor thread: each sees its own family's values for every bound switch (B's all differ)."""
    from yunshu_engine.arch.qwen35.kernels.omlx import (
        qwen35_verify_sdpa_split as seam,
    )
    from yunshu_engine.blocks import kv
    from yunshu_engine.kernels import (
        arming,
        attn_prefill,
        batch_invariant,
        gdn_prefill,
        nax_prefill,
    )

    scope.reset()
    arming.reset()

    def configure(fam, on):
        with scope.family_scope(fam):
            kv.set_dense_lane(on)
            batch_invariant.set_active(on)
            scope.put("gdn_enabled", on)
            scope.put("nax_enabled", on)
            scope.put("attn_enabled", on)
            gdn_prefill.configure_split(on, apc_aligned=on, family=fam)
            scope.set_state(fam, chunked=on, row_exact=on)
            arming.set_stock_rows(512 if on else 32)
            arming.configure_sum_policy(on)

    def observe():
        return (
            kv._STATE["dense_lane"],
            batch_invariant._STATE["active"],
            gdn_prefill._STATE["enabled"],
            gdn_prefill.split_enabled(),
            gdn_prefill.apc_aligned(),
            gdn_prefill._STATE["chunked"],
            nax_prefill._enabled,
            attn_prefill._STATE["enabled"],
            seam._MODEL_ROW_EXACT,
            arming.stock_rows(),
            arming.sum_policy(),
        )

    saved = (nax_prefill._enabled, dict(attn_prefill._STATE), dict(gdn_prefill._STATE))
    try:
        configure("famA", True)
        configure("famB", False)
        inner = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            a = scope.ScopedExecutor(inner, "famA")
            b = scope.ScopedExecutor(inner, "famB")
            first = a.submit(observe).result()
            second = b.submit(observe).result()
            third = a.submit(observe).result()
        finally:
            inner.shutdown()
        assert first == third
        assert first[:5] == (True,) * 5 and first[9] == 512
        assert second[0] is False and second[1] is False and second[9] == 32
        assert all(x != y for x, y in zip(first[:9], second[:9], strict=True)), (
            first,
            second,
        )
    finally:
        scope.reset()
        arming.reset()
        nax_prefill._enabled = saved[0]
        attn_prefill._STATE.update(saved[1])
        gdn_prefill._STATE.update(saved[2])
