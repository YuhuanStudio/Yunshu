"""CPU tests of the ANE FFN split's serving hook: layer order, validation, restore and rerun."""

import pytest

from yunshu_engine import ane_ffn_runtime as rt_mod


class FakeX:
    ndim = 3

    def __init__(self, rows, name="bfloat16"):
        self.shape = (1, rows, 8)
        self.dtype = type("D", (), {"__str__": lambda self: f"mlx.core.{name}"})()

    def reshape(self, *shape):
        return self


class FakeOut:
    def reshape(self, *shape):
        return self


class FakeSplit:
    def __init__(self, layers=3, fail_finish=False, minimum=512):
        self.layers = [None] * layers
        self.share = 0.235
        self.minimum_rows = minimum
        self.served_ms = 0.0
        self.reason = "boom"
        self.fail_finish = fail_finish
        self.calls = []
        self._retired = False

    def splits(self, rows):
        return rows >= self.minimum_rows and not self._retired

    def begin(self):
        self.calls.append("begin")
        return True

    def add(self, index, x, residual, rows):
        self.calls.append(("add", index, rows))
        return FakeOut()

    def finish(self):
        self.calls.append("finish")
        if self.fail_finish:
            self._retired = True
            return False
        return True

    def retired(self):
        return self._retired

    def close(self):
        pass


class FakePool:
    def __init__(self, ok=True):
        self.ok, self.state, self.retired_why = ok, "loaded", None

    def unload(self):
        self.state = "unloaded"
        return self.ok

    def load(self):
        self.state = "loaded"
        return self.ok

    def retire(self, why):
        self.retired_why = why


class Mlp:
    def __init__(self, index):
        self._ane_index = index


def run_layers(rt, rows):
    outs = []
    for i in range(len(rt.split.layers)):
        outs.append(rt.run(Mlp(i), FakeX(rows)))
    return outs


def test_split_chunk_runs_every_layer_and_finishes_once():
    rt = rt_mod.Runtime(FakeSplit(), "r")
    outs = run_layers(rt, 1024)
    assert all(o is not None for o in outs)
    assert rt.split.calls == [
        "begin",
        ("add", 0, 1024),
        ("add", 1, 1024),
        ("add", 2, 1024),
        "finish",
    ]
    assert rt.chunks_split == 1 and rt.chunks_gpu == 0


def test_short_or_batched_or_wrong_dtype_chunks_stay_on_the_gpu():
    rt = rt_mod.Runtime(FakeSplit(minimum=796), "r")
    assert run_layers(rt, 700) == [None, None, None]
    assert rt.chunks_gpu == 1 and rt.split.calls == []
    wrong = rt_mod.Runtime(FakeSplit(), "r")
    assert wrong.run(Mlp(0), FakeX(1024, "float16")) is None
    x = FakeX(1024)
    x.shape = (2, 1024, 8)
    assert wrong.run(Mlp(0), x) is None
    assert wrong.run(object(), FakeX(1024)) is None


def test_out_of_order_layer_falls_back_without_calling_the_split():
    rt = rt_mod.Runtime(FakeSplit(), "r")
    assert rt.run(Mlp(0), FakeX(1024)) is not None
    assert rt.run(Mlp(2), FakeX(1024)) is None  # layer 1 skipped
    rt.abandon()
    assert rt.split.calls[-1] == "finish"


def test_failed_validation_raises_and_guard_restores_and_reruns(monkeypatch):
    split = FakeSplit(fail_finish=True)
    rt = rt_mod.Runtime(split, "r")

    class Cache:
        def __init__(self):
            self.offset = 5
            self.cache = ["a", "b"]

    cache = Cache()
    runs = []

    def step():
        runs.append(rt.engaged)
        cache.offset += 7
        cache.cache = ["x", "y"]
        if rt.engaged:
            run_layers(rt, 1024)
        return "ok"

    assert rt_mod.guarded(rt, [cache], step) == "ok"
    assert runs == [True, False]  # rerun on the GPU alone
    assert (cache.offset, cache.cache) == (12, ["x", "y"])  # second run's own writes
    assert rt.failures == 1 and rt.engaged is False


def test_guard_is_transparent_without_runtime_or_after_retirement():
    assert rt_mod.guarded(None, [], lambda: 3) == 3
    split = FakeSplit()
    split._retired = True
    assert rt_mod.guarded(rt_mod.Runtime(split, "r"), [], lambda: 4) == 4


def test_setting_is_registered_off_by_default():
    from yunshu_engine import settings

    assert settings.REGISTRY["YUNSHU_ANE_FFN_SPLIT"].default == "off"
    with pytest.raises(Exception):  # noqa: B017
        settings.REGISTRY["YUNSHU_ANE_FFN_SPLIT"].choices.index("bogus")


def test_idle_release_unloads_and_the_next_step_reloads(monkeypatch):
    split = FakeSplit()
    split.pool = FakePool()
    rt = rt_mod.Runtime(split, "r")
    monkeypatch.setattr(rt_mod, "_RUNTIMES", rt_mod.weakref.WeakSet([rt]))
    assert (
        rt_mod.release_idle() is True and split.pool.state == "unloaded" and rt.released
    )
    assert rt_mod.release_idle() is False  # already released
    assert rt_mod.guarded(rt, [], lambda: "ok") == "ok"
    assert split.pool.state == "loaded" and not rt.released


def test_failed_reload_retires_to_the_gpu():
    split = FakeSplit()
    split.pool = FakePool(ok=False)
    rt = rt_mod.Runtime(split, "r")
    rt.released = True
    split.retired = lambda: split.pool.retired_why is not None
    assert rt_mod.guarded(rt, [], lambda: "gpu") == "gpu"
    assert split.pool.retired_why == "its program did not load again"


def test_install_without_declared_targets_leaves_the_gpu_alone(tmp_path):
    from types import SimpleNamespace

    class Target:
        pass

    lm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=Target())]))
    assert rt_mod.install(lm, tmp_path, "m") is None
    assert rt_mod.install(lm, tmp_path, "m", targets=()) is None
    assert rt_mod.install(lm, tmp_path, "m", targets=(int,)) is None
    assert rt_mod.runtime_of(lm) is None
    assert rt_mod.kernel_suffix(lm) == ""


class Dense:
    """Stands for the model's dense MLP class (shared by both models below)."""

    def __call__(self, x):
        return ("gpu", x)


class RunsSplit:
    def __init__(self, name):
        self.name, self.engaged, self.mlps = name, True, []

    def run(self, module, x):
        return (self.name, module._ane_index, x)


def test_two_models_in_one_process_never_share_a_runtime():
    """MS-059: the split is bound to the modules of one model, not patched onto the upstream class."""
    a, b = [Dense() for _ in range(2)], [Dense() for _ in range(2)]
    stock = Dense.__dict__["__call__"]
    ra = rt_mod.bind(RunsSplit("A"), a)
    assert Dense.__dict__["__call__"] is stock  # the class is untouched
    assert type(b[0]) is Dense and b[0](1) == ("gpu", 1)  # B is not A's
    assert [m(7) for m in a] == [("A", 0, 7), ("A", 1, 7)]
    # a second model with its own split does not take A's layers
    rt_mod.bind(RunsSplit("B"), b)
    assert [m(7) for m in b] == [("B", 0, 7), ("B", 1, 7)]
    assert [m(7) for m in a] == [("A", 0, 7), ("A", 1, 7)]
    # A's step is not a guarded one: its modules run the model's own call, B's split is unaffected
    ra.engaged = False
    assert a[0](3) == ("gpu", 3) and b[0](3) == ("B", 0, 3)
    from yunshu_engine.blocks import owned

    rt_mod.uninstall()
    assert owned.release(rt_mod.AneFfnMLP.OWNED_BY) == 0
    assert all(type(m) is Dense for m in a + b)


def test_closing_one_model_closes_only_its_runtime_and_its_apc_suffix():
    """M3: unload of A with B resident closes A's ANE program, clears its binding, and A's kernel id drops the split."""
    from types import SimpleNamespace

    def model(n, first_dense=True):
        mlps = [Dense() for _ in range(n)]
        layers = [SimpleNamespace(mlp=m) for m in mlps]
        if not first_dense:
            layers[0] = SimpleNamespace(mlp=object())  # layer 0 is not a dense MLP
        return SimpleNamespace(model=SimpleNamespace(layers=layers)), mlps

    class Closable(RunsSplit):
        def __init__(self, name):
            super().__init__(name)
            self.split = SimpleNamespace(
                close=lambda: self.__dict__.__setitem__("closed", True)
            )

    lm_a, a = model(2, first_dense=False)
    lm_b, b = model(2)
    ra, rb = Closable("A"), Closable("B")
    rt_mod.bind(ra, a[1:])
    rt_mod.bind(rb, b)
    suffix = "+ane-ffn-splash-v1"
    # layer 0 is not split, the model still is
    assert rt_mod.kernel_suffix(lm_a) == suffix
    assert rt_mod.kernel_suffix(lm_b) == suffix
    assert rt_mod.close(lm_a) is True
    assert getattr(ra, "closed", False) and not getattr(rb, "closed", False)
    assert rt_mod.kernel_suffix(lm_a) == "" and a[1]._ane_runtime is None
    assert type(a[1]) is Dense
    assert rt_mod.kernel_suffix(lm_b) == suffix and b[0](5) == ("B", 0, 5)
    assert rt_mod.close(lm_a) is False  # already closed
    rt_mod.uninstall()
    assert rt_mod.kernel_suffix(lm_b) == "" and getattr(rb, "closed", False)
