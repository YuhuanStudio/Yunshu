"""Per-request LoRA adapters on the round driver (generic layer, tiny llama on CPU).

Pinned: a row with an adapter decodes what mlx-lm's own ``LoRALinear`` model decodes; rows with other adapters or none
share the round without affecting each other (solo == concurrent); the base row equals the model without any adapter; the
dense layer applies each row's adapter (same tokens as the generic layer, solo == concurrent); an adapter on a layer type the bank cannot wrap fails the load of the adapter."""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.support.round_driver_textlm_support import (  # noqa: E402
    make,
    prompt,
    request,
    run,
    tiny_model,
)
from yunshu_engine.round_driver.lora import RowLoRABank  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


RANK = 4
SCALE = 8.0
TARGETS = ("q_proj", "v_proj", "down_proj")


def write_adapter(root, name: str, seed: int, peft: bool = False, model=None):
    """An mlx-lm adapter directory (adapters.safetensors) over the tiny llama's attention / MLP projections of layer 0
    (or PEFT's layout: ``adapter_model.safetensors`` with transposed ``lora_A`` / ``lora_B``)."""
    model = model if model is not None else tiny_model()
    d = root / name
    d.mkdir(parents=True)
    mx.random.seed(seed)
    tensors = {}
    for path, module in model.language_model.named_modules():
        if not path.startswith("model.layers.0.") or not path.endswith(TARGETS):
            continue
        out_dim, in_dim = module.weight.shape
        a = mx.random.normal((in_dim, RANK)) * 0.3
        b = mx.random.normal((RANK, out_dim)) * 0.3
        if peft:
            tensors[f"base_model.model.{path}.lora_A.weight"] = a.T
            tensors[f"base_model.model.{path}.lora_B.weight"] = b.T
        else:
            tensors[f"{path}.lora_a"] = a
            tensors[f"{path}.lora_b"] = b
    (d / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": RANK, "scale": SCALE}})
    )
    mx.save_safetensors(
        str(d / ("adapter_model.safetensors" if peft else "adapters.safetensors")),
        tensors,
    )
    return d


def adapter_engine(tmp_path, names=("one", "two"), peft=False, load=True):
    model = tiny_model()
    adapter = model
    bank = RowLoRABank(model.language_model)
    for i, n in enumerate(names):
        write_adapter(tmp_path / "adapters", n, seed=i + 1, peft=peft)
    assert bank.discover_adapters(str(tmp_path)) == sorted(names)
    adapter.language_model.row_adapters = bank
    if load:
        for n in names:
            bank.load_adapter(n)
    return model, adapter, bank


def with_adapter(adapter, ids, handle, name, n=10):
    r = request(adapter, ids, n=n, handle=handle)
    r.adapter = name
    return r


def reference_tokens(tmp_path, name, ids, n):
    """mlx-lm's own LoRALinear (merged by ``linear_to_lora_layers`` + ``load_weights``) greedy tokens."""
    from mlx_lm.tuner.lora import LoRALinear

    lm = tiny_model().language_model
    for path, module in list(lm.named_modules()):
        if path.startswith("model.layers.0.") and path.endswith(TARGETS):
            wrapped = LoRALinear.from_base(module, r=RANK, scale=SCALE)
            *parents, leaf = path.split(".")
            holder = lm
            for p in parents:
                holder = (
                    holder[int(p)] if isinstance(holder, list) else getattr(holder, p)
                )
            setattr(holder, leaf, wrapped)
    lm.load_weights(
        str(tmp_path / "adapters" / name / "adapters.safetensors"), strict=False
    )
    mx.eval(lm.parameters())
    cache = lm.make_cache()
    logits = lm(mx.array(ids, dtype=mx.int32)[None], cache=cache).logits
    got = []
    for _ in range(n):
        tok = int(mx.argmax(logits[0, -1]).item())
        got.append(tok)
        logits = lm(mx.array([[tok]], dtype=mx.int32), cache=cache).logits
    return got


def test_an_adapter_row_equals_mlx_lm_lora_linear(tmp_path):
    _model, adapter, _bank = adapter_engine(tmp_path)
    ids = prompt(14)
    got = run(make(adapter), [with_adapter(adapter, ids, "r", "one")])["r"]
    assert got == reference_tokens(tmp_path, "one", ids, 10)
    base = run(make(adapter), [request(adapter, ids, n=10, handle="b")])["b"]
    assert (
        got != base
    )  # the adapter changes the reply (a vacuous adapter would pass the line above)


def test_an_adapter_loaded_after_the_layer_is_built_reaches_the_bound_blocks(tmp_path):
    """Production order: the layer (and its BlockedAttention / BlockedMLP wrappers) exists first, the adapter loads at request
    time. The row's reply is mlx-lm's LoRALinear reply, not the base model's."""
    from yunshu_engine.blocks import native

    model, adapter, bank = adapter_engine(tmp_path, names=("one",), load=False)
    ids = prompt(14)
    driver = make(adapter)
    layer0 = model.language_model.model.layers[0]
    assert isinstance(
        layer0.self_attn, native.BlockedAttention
    )  # the blocks are bound: the order below is the served one
    assert isinstance(layer0.mlp, native.BlockedMLP)
    bank.load_adapter("one")
    got = run(driver, [with_adapter(adapter, ids, "r", "one")])["r"]
    assert got == reference_tokens(tmp_path, "one", ids, 10)
    base = run(make(adapter), [request(adapter, ids, n=10, handle="b")])["b"]
    assert got != base


def test_the_dense_layer_sees_an_adapter_loaded_after_it_is_built(tmp_path):
    from tests.support.round_driver_dense_support import make as make_dense
    from tests.support.round_driver_dense_support import tiny_dense

    model = tiny_dense()
    adapter = model
    bank = RowLoRABank(model.language_model)
    write_adapter(tmp_path / "adapters", "one", seed=1, model=model)
    bank.discover_adapters(str(tmp_path))
    adapter.language_model.row_adapters = bank
    driver = make_dense(adapter, True)  # built first
    bank.load_adapter("one")
    ids = prompt(14)
    got = run(driver, [with_adapter(adapter, ids, "r", "one")])["r"]
    base = run(make_dense(adapter, True), [request(adapter, ids, n=10, handle="b")])[
        "b"
    ]
    assert got != base
    # the generic layer (the model's own forward) decodes the same tokens
    assert (
        run(make_dense(adapter, False), [with_adapter(adapter, ids, "r", "one")])["r"]
        == got
    )


def test_a_peft_adapter_loads_to_the_same_delta(tmp_path):
    _model, adapter, _bank = adapter_engine(tmp_path / "m", names=("one",))
    _pm, padapter, _pbank = adapter_engine(tmp_path / "p", names=("one",), peft=True)
    ids = prompt(11, salt=3)
    mlx = run(make(adapter), [with_adapter(adapter, ids, "r", "one")])["r"]
    peft = run(make(padapter), [with_adapter(padapter, ids, "r", "one")])["r"]
    assert mlx == peft


def test_rows_with_different_adapters_do_not_affect_each_other(tmp_path):
    _model, adapter, _bank = adapter_engine(tmp_path)
    a, b, c = prompt(14), prompt(9, salt=4), prompt(12, salt=6)

    def rows():
        return [
            with_adapter(adapter, a, "one", "one"),
            with_adapter(adapter, b, "two", "two"),
            request(adapter, c, n=10, handle="base"),
        ]

    solo = {r.handle: run(make(adapter), [r])[r.handle] for r in rows()}
    together = run(make(adapter), rows())
    staggered = run(make(adapter), rows(), join_at={"two": 3, "base": 5})
    assert together == solo
    assert staggered == solo
    # the base row is the model without adapters, the adapter rows are not
    plain = {
        h: run(make(adapter), [request(adapter, p, n=10, handle=h)])[h]
        for h, p in (("one", a), ("two", b))
    }
    assert (
        solo["base"]
        == run(make(adapter), [request(adapter, c, n=10, handle="base")])["base"]
    )
    assert solo["one"] != plain["one"] and solo["two"] != plain["two"]


def test_the_dense_layer_applies_each_rows_adapter(tmp_path):
    from tests.support.round_driver_dense_support import make as make_dense
    from tests.support.round_driver_dense_support import tiny_dense

    model = tiny_dense()
    adapter = model
    bank = RowLoRABank(model.language_model)
    for i, n in enumerate(("one", "two")):
        write_adapter(tmp_path / "adapters", n, seed=i + 1, model=model)
    bank.discover_adapters(str(tmp_path))
    adapter.language_model.row_adapters = bank
    for n in ("one", "two"):
        bank.load_adapter(n)
    a, b, c = prompt(14), prompt(9, salt=4), prompt(12, salt=6)

    def rows():
        return [
            with_adapter(adapter, a, "one", "one"),
            with_adapter(adapter, b, "two", "two"),
            request(adapter, c, n=10, handle="base"),
        ]

    solo = {r.handle: run(make_dense(adapter, True), [r])[r.handle] for r in rows()}
    assert run(make_dense(adapter, True), rows()) == solo
    assert run(make_dense(adapter, True), rows(), join_at={"two": 3, "base": 5}) == solo
    # the generic layer (the model's own forward per row) decodes the same tokens
    assert run(make_dense(adapter, False), rows()) == solo
    base = run(make_dense(adapter, True), [request(adapter, a, n=10, handle="x")])["x"]
    assert solo["one"] != base


def test_the_dense_layer_refuses_an_adapter_that_targets_the_head():
    from types import SimpleNamespace

    from tests.support.round_driver_dense_support import tiny_dense
    from yunshu_engine.round_driver import dense

    model = tiny_dense()
    lm = model.language_model
    lm.row_adapters = SimpleNamespace(weights={"bad": {"lm_head": (None, None, 1.0)}})
    batch = dense.DenseBatch(lm)
    row = SimpleNamespace(req=SimpleNamespace(adapter="bad"))
    with pytest.raises(ValueError, match="does not apply"):
        batch._check_adapters([row])


def test_a_layer_without_adapter_support_refuses_an_adapter_row():
    from dataclasses import replace

    adapter = tiny_model()
    d = make(adapter)
    d.layer.caps = replace(
        d.layer.caps, row_adapters=False
    )  # a layer like the packed ones
    with pytest.raises(ValueError, match="LoRA"):
        d.add(with_adapter(adapter, prompt(8), "r", "one"))


def test_an_adapter_for_a_missing_projection_fails_to_load(tmp_path):
    model = tiny_model()
    bank = RowLoRABank(model.language_model)
    d = tmp_path / "adapters" / "bad"
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": RANK, "lora_alpha": RANK}))
    mx.save_safetensors(
        str(d / "adapters.safetensors"),
        {
            "model.layers.9.self_attn.q_proj.lora_a": mx.zeros((32, RANK)),
            "model.layers.9.self_attn.q_proj.lora_b": mx.zeros((RANK, 32)),
        },
    )
    bank.discover_adapters(str(tmp_path))
    with pytest.raises(ValueError, match="not a projection"):
        bank.load_adapter("bad")
    assert not bank.is_registered("nope")


def test_a_live_row_keeps_its_adapter_while_another_request_loads_one(tmp_path):
    model, adapter, bank = adapter_engine(tmp_path, load=False)
    bank.max_loras = 1
    bank.load_adapter("one")
    d = make(adapter)
    ids = prompt(12)
    r = with_adapter(adapter, ids, "a", "one", n=10)
    d.add(r)
    d.step()  # the row is live and decoding under adapter one
    with pytest.raises(RuntimeError, match="in use"):
        # max_loras 1: the only loaded adapter is held by the row, so nothing is evicted
        bank.load_adapter("two")
    assert set(bank.weights) == {"one"}
    got = []
    while d.busy():
        got += [e.token for e in d.step() if e.handle == r.handle]
    assert bank._adapters["one"].ref_count == 0  # released when the row left
    assert len(got) >= 1
    bank.load_adapter("two")  # idle now: one is evicted for two
    assert set(bank.weights) == {"two"}
