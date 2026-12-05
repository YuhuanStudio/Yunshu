"""MTP head of a checkpoint on the generic layer: detection, the family's declared drafter, fail-closed
loading, and the per-row drafter's plumbing (hidden / token pairing, positions, rollback, spec on == spec off).

The head below is a stand-in with the upstream autoregressive MTP contract (``make_cache`` / ``_forward_tokens`` /
``_lm_head_fn``, state kept on the model). It looks the true continuation up by absolute position, so a wrong
pairing or position bookkeeping shows as zero accepted drafts, and every third proposal is deliberately wrong.
"""

from __future__ import annotations

import json

import pytest

from tests.support.round_driver_generic_support import cpu_and_clear_log  # noqa: F401,F811

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support.round_driver_block_drafter_support import (  # noqa: E402
    Handle,
    TapLM,
    _driver,
    _req,
)
from tests.support.round_driver_generic_support import (  # noqa: E402
    VOCAB,
    prompt,
    reference,
    run,
    tokens,
)
from yunshu_engine.arch import registry  # noqa: E402
from yunshu_engine.round_driver import generic, mtp_head  # noqa: E402


def _ckpt(tmp_path, depth=1, dspark=False, keys=None):
    cfg = {
        "model_type": "glm5_next",
        "text_config": {"num_nextn_predict_layers": depth},
    }
    if dspark:
        cfg["dspark_target_layer_ids"] = [1, 2]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    wm = {"language_model.model.layers.0.input_layernorm.weight": "a.safetensors"}
    for k in (
        keys
        if keys is not None
        else (
            "language_model.mtp.0.eh_proj.weight",
            "language_model.mtp.0.block.self_attn.q_a_proj.weight",
        )
    ):
        wm[k] = "b.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wm})
    )
    return str(tmp_path)


def test_detects_a_head_by_config_depth_and_mtp_tensors(tmp_path):
    found = mtp_head.detect(_ckpt(tmp_path))
    assert found is not None and found["stages"] == [0] and found["depth"] == 1
    for sub, kw in (
        ("d0", {"depth": 0}),
        ("ds", {"dspark": True}),
        ("no", {"keys": ()}),
    ):
        d = tmp_path / sub
        d.mkdir()
        assert mtp_head.detect(_ckpt(d, **kw)) is None
    assert mtp_head.detect(str(tmp_path / "missing")) is None
    bare = tmp_path / "bare"
    bare.mkdir()
    assert mtp_head.detect(_ckpt(bare, keys=("mtp.0.eh_proj.weight",))) is not None


def test_the_family_declares_its_drafter_and_renames_as_data():
    spec = registry.traits("glm5_next").mtp_head
    assert spec is not None and spec.drafter == "glm5_next_mtp"
    assert registry.traits("deepseek_v4").mtp_head is None
    assert registry.traits("llama").mtp_head is None
    names = mtp_head.rename(
        {
            "language_model.mtp.0.block.self_attn.q_a_proj.weight": 1,
            "language_model.mtp.0.block.mlp.gate.weight": 2,
            "language_model.mtp.0.norm.weight": 3,
            "language_model.mtp.0.enorm.weight": 4,
            "language_model.mtp.0.eh_proj.weight": 5,
            "language_model.model.layers.0.input_layernorm.weight": 6,
        },
        spec.rules,
    )
    assert names == {
        "mtp_block.self_attn.q_a_proj.weight": 1,
        "mtp_block.mlp.gate.weight": 2,
        "shared_head_norm.weight": 3,
        "enorm.weight": 4,
        "eh_proj.weight": 5,
    }


def test_the_declared_drafter_package_exists_upstream():
    import importlib

    spec = registry.traits("glm5_next").mtp_head
    pkg = importlib.import_module(f"mlx_vlm.speculative.drafters.{spec.drafter}")
    assert hasattr(pkg, "Model") and hasattr(pkg, "ModelConfig")


def test_a_head_without_a_declared_drafter_or_that_fails_to_load_is_an_error(tmp_path):
    from yunshu_engine.arch.manifest import MtpHead
    from yunshu_engine.round_driver.draftlm import build_row_drafters

    root = _ckpt(tmp_path)
    with pytest.raises(RuntimeError, match="declares no MTP-head drafter"):
        build_row_drafters(object(), root, None, None, checkpoint_head=True)
    with pytest.raises(RuntimeError, match="MTP head requested"):
        build_row_drafters(
            object(),
            root,
            None,
            None,
            checkpoint_head=True,
            mtp_head=MtpHead("glm5_next_mtp"),
        )


def test_a_head_that_does_not_fit_is_refused_and_a_deeper_head_is_unsupported(tmp_path):
    import struct

    root = _ckpt(tmp_path)
    header = {
        "language_model.mtp.0.eh_proj.weight": {
            "dtype": "U8",
            "shape": [1000],
            "data_offsets": [0, 1000],
        }
    }
    raw = json.dumps(header).encode()
    (tmp_path / "b.safetensors").write_bytes(
        struct.pack("<Q", len(raw)) + raw + bytes(1000)
    )
    found = mtp_head.detect(root)
    assert mtp_head.head_bytes(root, found["index"]) == 1000
    spec = registry.traits("glm5_next").mtp_head
    with pytest.raises(MemoryError, match="would swap"):
        mtp_head.MtpHead.load(root, object(), spec, room_bytes=999)
    deep = tmp_path / "deep"
    deep.mkdir()
    with pytest.raises(ValueError, match="only a one-layer head"):
        mtp_head.MtpHead.load(_ckpt(deep, depth=3), object(), spec)


class HiddenLM(TapLM):
    """TapLM that also returns the final normed hidden for ``return_hidden=True`` (the upstream call)."""

    def __call__(self, inputs, inputs_embeds=None, cache=None, **kwargs):
        want = kwargs.pop("return_hidden", False)
        x = self.embed(inputs) if inputs_embeds is None else inputs_embeds
        for block, c in zip(self.blocks, cache, strict=True):
            x = block(x, c)
        x = mx.fast.rms_norm(x, None, 1e-6)
        h = x
        if kwargs.get("logits_to_keep") is not None:
            x = x[:, -kwargs["logits_to_keep"] :]
        out = type("Out", (), {})()
        out.logits = self.embed.as_linear(x)
        out.hidden_states = [h] if want else None
        return out


class FakeMtp:
    """The upstream MTP drafter contract with a lookup instead of weights."""

    def __init__(self, full):
        self.full = full
        self._cache, self._next_position = [], 0
        self.feeds: list[tuple[int, list[int], mx.array]] = []
        self.calls = 0
        self.last = 0
        self.sessions = []

    def make_cache(self):
        from mlx_vlm.models.cache import KVCache

        self.sessions.append([KVCache()])
        return self.sessions[-1]

    def _forward_tokens(self, toks, hidden, dtype, **kw):
        t = int(toks.shape[1])
        self.feeds.append(
            (self._next_position, [int(v) for v in toks[0].tolist()], hidden)
        )
        zeros = mx.zeros((1, 1, t, 2))
        self._cache[0].update_and_fetch(zeros, zeros)
        self._next_position += t
        self.last = self._next_position - 1
        h = hidden[:, :t]
        return h, h

    def _lm_head_fn(self, h):
        self.calls += 1
        want = self.full[self.last + 2] if self.last + 2 < len(self.full) else 0
        if self.calls % 3 == 0:
            want = (want + 1) % VOCAB
        return mx.eye(VOCAB)[want][None, None] * 10.0


def _drafter(lm, ids, n, window=None):
    ref = reference(lm, ids, n + 8)
    fake = FakeMtp(list(ids) + list(ref))
    d = mtp_head.MtpDrafter(mtp_head.MtpHead(fake))
    if window:
        d.window = window
    return d, fake, ref


def test_drafts_land_and_tokens_equal_plain_decode():
    lm = HiddenLM()
    ids = prompt(14)
    n = 30
    d, fake, ref = _drafter(lm, ids, n)
    h = Handle()
    out = run(_driver(lm, [d]), [_req(lm, ids, n, h)])
    assert tokens(out, h) == ref[:n]  # spec on == spec off
    assert h.stats.spec_accepted > 0 and h.stats.spec_drafted > h.stats.spec_accepted
    # first feed: positions 0..13, each hidden row j paired with the token at j + 1 (the pending token last)
    pos, toks, hid = fake.feeds[0]
    assert pos == 0 and toks[: len(ids)] == list(ids[1:]) + [ref[0]]
    full = lm(
        mx.array(ids, dtype=mx.int32)[None], cache=lm_cache(lm), return_hidden=True
    ).hidden_states[0]
    assert mx.allclose(hid[0, : len(ids)], full[0], atol=1e-4).item()
    # rolled back chain: the head's cache holds committed positions only (never more than the context)
    cache = fake.sessions[0][0]
    assert int(cache.offset) <= len(ids) + n


def lm_cache(lm):
    from mlx_vlm.models.cache import KVCache

    return [KVCache() for _ in lm.blocks]


def test_a_window_shorter_than_the_prompt_keeps_absolute_positions():
    lm = HiddenLM()
    ids = prompt(20)
    n = 24
    d, fake, ref = _drafter(lm, ids, n, window=6)
    h = Handle()
    out = run(_driver(lm, [d]), [_req(lm, ids, n, h)])
    assert tokens(out, h) == ref[:n]
    assert fake.feeds[0][0] == len(ids) - 6  # the tail's first position, not 0
    assert h.stats.spec_accepted > 0


def test_the_cache_transaction_path_rolls_the_chain_back_too(monkeypatch):
    monkeypatch.setattr(mtp_head, "_trimmable", lambda c, extra: False)
    lm = HiddenLM()
    ids = prompt(14)
    n = 24
    d, fake, ref = _drafter(lm, ids, n)
    h = Handle()
    out = run(_driver(lm, [d]), [_req(lm, ids, n, h)])
    assert tokens(out, h) == ref[:n]
    assert h.stats.spec_accepted > 0


def test_concurrent_rows_keep_their_own_head_state():
    lm = HiddenLM()
    prompts = [prompt(12, 1), prompt(15, 2)]
    n = 24
    made = [_drafter(lm, p, n) for p in prompts]
    hs = [Handle(), Handle()]
    out = run(
        _driver(lm, [m[0] for m in made]),
        [_req(lm, p, n, h) for p, h in zip(prompts, hs, strict=True)],
    )
    for (_, _, ref), h in zip(made, hs, strict=True):
        assert tokens(out, h) == ref[:n]
    assert all(h.stats.spec_accepted > 0 for h in hs)


def test_the_last_hidden_tap_asks_the_model_for_return_hidden():
    class Row:
        ngram = mtp_head.MtpDrafter(mtp_head.MtpHead(FakeMtp([0] * 4)))

    assert generic.tap_kwargs(Row) == {"return_hidden": True}
    assert generic.tap_kwargs(object()) == {}


def _tiny_upstream_head():
    from mlx_vlm.speculative.drafters import glm5_next_mtp as pkg

    text = {
        "model_type": "glm5_next_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 24,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 0,
        "v_head_dim": 16,
        "qk_head_dim": 16,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "vocab_size": 100,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 8,
        "index_kpool": 4,
        "num_nextn_predict_layers": 1,
        "first_k_dense_replace": 1,
        "rms_norm_eps": 1e-5,
        "hc_mult": 2,
        "max_position_embeddings": 256,
    }
    cfg = pkg.ModelConfig.from_dict(
        {
            "model_type": "glm5_next_mtp",
            "text_config": mtp_head.drafter_text_config({"text_config": text}),
        }
    )
    return pkg.Model(cfg), text


def test_checkpoint_layout_names_map_onto_the_real_upstream_drafter():
    """A checkpoint-layout tensor set (unfused q_a / kv_a and shared gate / up, as the oQ checkpoint stores them)
    renamed by the family's rules and sanitized by the drafter covers exactly the drafter's parameters."""
    from mlx.utils import tree_flatten

    model, text = _tiny_upstream_head()
    params = dict(tree_flatten(model.parameters()))
    spec = registry.traits("glm5_next").mtp_head
    ckpt = {}
    for name, value in params.items():
        key = name
        if key.startswith("mtp_block."):
            key = "block." + key[len("mtp_block.") :]
        elif key.startswith("shared_head_norm."):
            key = "norm." + key[len("shared_head_norm.") :]
        if ".qkv_a_proj." in key:
            q = text["q_lora_rank"]
            ckpt[key.replace("qkv_a_proj", "q_a_proj")] = value[:q]
            ckpt[key.replace("qkv_a_proj", "kv_a_proj_with_mqa")] = value[q:]
        elif ".shared_experts.gate_up_proj." in key:
            half = value.shape[0] // 2
            ckpt[key.replace("gate_up_proj", "gate_proj")] = value[:half]
            ckpt[key.replace("gate_up_proj", "up_proj")] = value[half:]
        else:
            ckpt[key] = value
    raw = {f"language_model.mtp.0.{k}": v for k, v in ckpt.items()}
    raw["language_model.model.layers.0.input_layernorm.weight"] = mx.zeros((1,))
    mapped = model.sanitize(mtp_head.rename(raw, tuple(spec.rules)))
    assert set(mapped) == set(params)
    assert all(mapped[k].shape == params[k].shape for k in params)
