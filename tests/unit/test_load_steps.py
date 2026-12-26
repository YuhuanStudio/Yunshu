"""A load reads its weight files beside the MLX thread (``Engine.prefetch_weights``) and hands the promise over as it reads."""

import asyncio
import threading

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.support.cpu_models import build_qwen3_dir, qwen_vocab_gguf, session_dir  # noqa: E402
from tests.support.fixed_host import fixed_host  # noqa: E402
from tests.unit.test_load_reserve import GB, WEIGHTS, Mac, _open  # noqa: E402
from yunshu_engine.memory_ledger import run_read  # noqa: E402


def test_the_reading_thread_hands_over_what_it_read():
    mac = Mac(40 * GB)
    on = []

    def read(handed):
        on.append(threading.current_thread().name)
        mac.allocate(3 * GB)
        mac.fault(3 * GB)
        handed(3 * GB)

    async def main():
        with _open(mac.ledger) as lease:
            await run_read(read)
            return lease.nbytes

    assert asyncio.run(main()) == WEIGHTS - 3 * GB
    assert on[0].startswith("yunshu-weights")
    assert mac.ledger.committed_bytes() == 0


def test_a_read_cancelled_while_it_runs_keeps_the_promise_until_it_ends():
    mac = Mac(40 * GB)
    inside, go = threading.Event(), threading.Event()

    def read(handed):
        inside.set()
        assert go.wait(5)

    async def main():
        async def load():
            with _open(mac.ledger):
                await run_read(read)

        task = asyncio.create_task(load())
        await asyncio.to_thread(inside.wait, 5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        held = mac.ledger.committed_bytes()
        go.set()
        await run_read(lambda handed: None)  # the queue's next: the first is over
        return held

    assert asyncio.run(main()) == WEIGHTS
    assert mac.ledger.committed_bytes() == 0


@pytest.mark.skipif(
    qwen_vocab_gguf() is None,
    reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
)
def test_load_takes_the_prefetched_weights_and_reads_no_file_again(monkeypatch):
    from yunshu_engine.engine import Engine

    path = build_qwen3_dir(session_dir("qwen3-load-steps"), vocab_size=151936)
    eng = Engine(str(path))
    handed: list[int] = []
    reader = threading.Thread(target=eng.prefetch_weights, args=(handed.append,))
    reader.start()  # another thread than the one that loads: the arrays must be usable there
    reader.join(60)
    files = list(path.glob("*.safetensors"))
    assert sum(handed) > 0 and len(handed) == len(files)

    def no_read(*a, **k):
        raise AssertionError("a weight file was read twice")

    monkeypatch.setattr(mx, "load", no_read)
    # SPEC-116: load is where the runner and its gate are built, and the gate reads the host. This test is
    # about the prefetch promise, not the machine's free memory. The other tests here build their engine with
    # Engine.__new__ and no model, so they reach no gate.
    with fixed_host(monkeypatch):
        eng.load()
    weight = eng._model.language_model.model.layers[0].mlp.gate_proj.weight
    mx.eval(weight * 1)  # a graph over a prefetched array, evaluated on this thread
    assert eng._prefetched is None


def test_a_load_given_up_stops_reading_and_keeps_nothing(tmp_path, monkeypatch):
    """H130 F4."""
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    (tmp_path / "config.json").write_text("{}")
    for i in range(3):
        mx.save_safetensors(str(tmp_path / f"m{i}.safetensors"), {f"w{i}": mx.ones(4)})
    eng._model_path = str(tmp_path)
    eng._reading_stop = threading.Event()
    read = []
    monkeypatch.setattr(eng, "_resolve_estream_resident", lambda p: 0.0, raising=False)
    monkeypatch.setattr(eng, "_preflight_memory", lambda p: None, raising=False)

    class Hooks:
        max_ops_per_buffer = None

        def ple_from_files(self, config, path):
            return False

    monkeypatch.setattr(
        "yunshu_engine.engine_load.registry.load_hooks", lambda c: Hooks()
    )
    monkeypatch.setattr("mlx_vlm.utils.load_config", lambda p: {})
    monkeypatch.setattr("mlx_lm.utils.load_config", lambda p: {})

    def handed(n):
        read.append(n)
        eng._reading_stop.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        eng.prefetch_weights(handed)
    assert len(read) == 1 and eng._prefetched is None


def _reading_engine(tmp_path, monkeypatch, files):
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    (tmp_path / "config.json").write_text("{}")
    for i in range(files):
        mx.save_safetensors(str(tmp_path / f"m{i}.safetensors"), {f"w{i}": mx.ones(4)})
    eng._model_path = str(tmp_path)
    eng._reading_stop = threading.Event()
    monkeypatch.setattr(eng, "_resolve_estream_resident", lambda p: 0.0, raising=False)
    monkeypatch.setattr(eng, "_preflight_memory", lambda p: None, raising=False)

    class Hooks:
        max_ops_per_buffer = None

        def ple_from_files(self, config, path):
            return False

    monkeypatch.setattr(
        "yunshu_engine.engine_load.registry.load_hooks", lambda c: Hooks()
    )
    monkeypatch.setattr("mlx_vlm.utils.load_config", lambda p: {})
    monkeypatch.setattr("mlx_lm.utils.load_config", lambda p: {})
    return eng


def test_a_stop_during_the_last_file_keeps_nothing(tmp_path, monkeypatch):
    eng = _reading_engine(tmp_path, monkeypatch, 1)
    with pytest.raises(RuntimeError, match="cancelled"):
        eng.prefetch_weights(lambda n: eng._reading_stop.set())
    assert eng._prefetched is None  # the last file: nothing is kept


def test_a_cancelled_start_stops_the_reading_at_once(tmp_path, monkeypatch):
    import asyncio

    from yunshu_engine import memory_ledger
    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    eng._model, eng._model_path = None, str(tmp_path)

    async def never(*a):
        await asyncio.sleep(60)

    async def disposed(*a, **k):
        return None

    monkeypatch.setattr(memory_ledger, "run_read", never)
    monkeypatch.setattr(eng, "_dispose_failed_start", disposed)

    async def run():
        task = asyncio.ensure_future(eng.start())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return eng._reading_stop.is_set()

    assert asyncio.run(run())


def test_a_load_given_up_by_the_manager_ends_at_the_next_file():
    """Cancel or shutdown during the reading: the lease says so and the read raises (B-615)."""
    from yunshu_engine.memory_ledger import MemoryLedger

    ledger = MemoryLedger()
    with ledger.loading("load:x", 100, lambda why: None) as load:
        load.brought(10)
        load.given_up.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            load.brought(10)


def test_cancel_and_shutdown_tell_the_running_load():
    import asyncio

    from yunshu_engine.model_manager import ModelManager

    manager = ModelManager.__new__(ModelManager)
    manager._cancelled_loads, manager._loads = set(), {}
    entry = type("E", (), {"is_loading": True, "is_loaded": False})()
    manager._entries, manager._room_waiters = {"x": entry}, {}
    load = type("L", (), {"given_up": threading.Event()})()
    manager._loads["x"] = load
    manager._room_waiters = {"x": 0}
    assert manager.cancel_load("x") and load.given_up.is_set()

    load.given_up.clear()
    manager._loading_events, manager._shutting_down = {}, False
    manager._ledger = type("G", (), {"unload_idle_models": None})()
    manager._entries = {"x": entry}
    asyncio.run(manager.shutdown())
    assert load.given_up.is_set()


def test_a_load_given_up_before_the_read_reads_no_file_and_keeps_nothing(
    tmp_path, monkeypatch
):
    """H131 P3."""
    eng = _reading_engine(tmp_path, monkeypatch, 2)
    eng._reading_stop.set()
    monkeypatch.setattr(mx, "load", lambda *a, **k: pytest.fail("a file was read"))
    with pytest.raises(RuntimeError, match="cancelled"):
        eng.prefetch_weights(None)
    assert eng._prefetched is None


@pytest.mark.parametrize("first, then", [(True, False), (False, True), (True, True)])
def test_the_table_may_change_its_place_between_reading_and_load(
    tmp_path, monkeypatch, first, then
):
    """Read with little memory the table stays in its files; with more memory a moment later the load wants it resident.
    Its arrays then hung on the reading thread's stream: "There is no Stream(cpu, 0) in current thread"."""
    from yunshu_engine import engine_load

    eng = _reading_engine(tmp_path, monkeypatch, files=2)

    class Hooks:
        max_ops_per_buffer = None

        def ple_from_files(self, config, path):
            return first

        def is_external_tensor(self, key):
            return key == "w1"

    monkeypatch.setattr(engine_load.registry, "load_hooks", lambda c: Hooks())
    reader = threading.Thread(target=eng.prefetch_weights)
    reader.start()
    reader.join(60)
    files = sorted(str(f) for f in tmp_path.glob("*.safetensors"))
    weights = eng._take_weights(tmp_path, files, Hooks(), then)
    assert set(weights) == {"w0", "w1"} and eng._prefetched is None
    needed = [v for k, v in weights.items() if not (then and k == "w1")]
    mx.eval(*needed)
    assert all(v.sum().item() == 4 for v in needed)
