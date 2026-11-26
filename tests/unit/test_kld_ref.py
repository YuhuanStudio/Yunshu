"""KLD reference (scripts/kldcap): metric math, cache key, manifest, ref engagement, capture arch (CPU).

The A/B side (applicability, capture job argv) is in test_verify_ab_stats.py."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from kldcap import corpus, metrics, stage  # noqa: E402


def window(ids, probs, tokens=None):
    ids = np.array(ids, dtype=np.int32)
    lp = np.log(np.array(probs, dtype=np.float32))
    n = ids.shape[0]
    return metrics.Window(
        ids, lp, np.full(n, -1.0, np.float32), np.arange(n, dtype=np.int32)
    )


def one(ids, probs):
    return window([ids], [probs])


def test_kld_of_identical_distributions_is_zero_and_matches_the_formula():
    ref = one([1, 2, 3], [0.5, 0.3, 0.1])
    assert metrics.kld_per_position(ref, ref)[0] == pytest.approx(0.0, abs=1e-9)
    arm = one([1, 2, 3], [0.4, 0.4, 0.1])
    want = (
        0.5 * math.log(0.5 / 0.4)
        + 0.3 * math.log(0.3 / 0.4)
        + 0.1 * math.log(1)
        + 0.1 * math.log(0.1 / 0.1)
    )
    assert metrics.kld_per_position(ref, arm)[0] == pytest.approx(want, abs=1e-6)


def test_missing_reference_token_takes_the_arms_floor_and_remainder_is_bucketed():
    ref = one([1, 2], [0.6, 0.3])  # remainder 0.1
    arm = one([1, 9], [0.7, 0.2])  # token 2 missing: floor 0.2; remainder 0.1
    p_rest, q_rest = 0.1, 1 - (0.7 + 0.2)
    want = (
        0.6 * math.log(0.6 / 0.7)
        + 0.3 * math.log(0.3 / 0.2)
        + p_rest * math.log(p_rest / q_rest)
    )
    assert metrics.kld_per_position(ref, arm)[0] == pytest.approx(want, abs=1e-6)


def test_agreement_and_perplexity():
    a = window([[1, 2, 3, 4, 5, 6]], [[0.3, 0.2, 0.1, 0.1, 0.1, 0.1]])
    b = window([[1, 2, 3, 4, 9, 8]], [[0.3, 0.2, 0.1, 0.1, 0.1, 0.1]])
    assert metrics.top1_agreement(a, b)[0] == 1.0
    assert metrics.top5_overlap(a, b)[0] == pytest.approx(0.8)
    w = metrics.Window(
        np.zeros((3, 1), np.int32),
        np.zeros((3, 1), np.float32),
        np.array([-1.0, -3.0, np.nan], np.float32),
        np.arange(3, dtype=np.int32),
    )
    assert metrics.perplexity(w) == pytest.approx(math.exp(2.0))


def test_depth_curve_buckets_positions_by_context_depth():
    curve = metrics.depth_curve(
        np.concatenate([np.full(1024, 1.0), np.full(1024, 3.0)])
    )
    assert curve["0-1024"] == 1.0 and curve["1024-2048"] == 3.0


def test_summarize_fails_closed_on_a_missing_window():
    w = one([1, 2], [0.5, 0.4])
    with pytest.raises(RuntimeError):
        metrics.summarize({"a": w, "b": w}, {"a": w})


def test_verdict_passes_equal_and_fails_a_worse_candidate_or_lower_top1():
    base = dict(kld_mean=0.010, top1=0.95)
    assert metrics.verdict(base, dict(kld_mean=0.010, top1=0.95), 0.001, 0.002)[0]
    assert metrics.verdict(base, dict(kld_mean=0.0119, top1=0.95), 0.001, 0.002)[
        0
    ]  # <= 1.1 x + eps
    ok, why = metrics.verdict(base, dict(kld_mean=0.0125, top1=0.95), 0.001, 0.002)
    assert not ok and "KLD" in why[0]
    ok, why = metrics.verdict(base, dict(kld_mean=0.010, top1=0.94), 0.001, 0.002)
    assert not ok and "top-1" in why[0]


def test_cache_key_changes_with_every_component():
    base = ("cand", "abc-d1", "model-id", {"A": "1"}, "corpus", "prefill")
    key = stage.cache_key(*base)
    assert stage.cache_key(*base) == key
    for i, other in enumerate(
        ["base", "abc-d2", "model-2", {"A": "2"}, "corpus2", "decode"]
    ):
        changed = list(base)
        changed[i] = other
        assert stage.cache_key(*changed) != key


def test_manifest_is_consistent_and_corpus_text_fails_closed(tmp_path):
    doc = corpus.load_manifest()
    assert (
        doc["total_tokens"] == sum(w["tokens"] for w in doc["windows"])
        and 190_000 < doc["total_tokens"] < 210_000
    )
    assert {w["id"].split("-")[1] for w in doc["windows"]} == {"8k", "32k"}
    windows = [dict(id="w-8k-0", group="prose", tokens=5, text="hello world")]
    manifest = tmp_path / "manifest.json"
    corpus.write(windows, root=tmp_path, manifest=manifest)
    assert corpus.load_texts(tmp_path, manifest)[0]["text"] == "hello world"
    (tmp_path / "v1" / "w-8k-0.txt").write_text("changed")
    with pytest.raises(RuntimeError, match="manifest sha"):
        corpus.load_texts(tmp_path, manifest)
    (tmp_path / "v1" / "w-8k-0.txt").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        corpus.load_texts(tmp_path, manifest)
    doc = json.loads(manifest.read_text())
    doc["windows"][0]["tokens"] = 6
    manifest.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError, match="corpus_sha"):
        corpus.load_manifest(manifest)


def test_incomplete_or_malformed_arm_cache_fails_closed(tmp_path):
    manifest = dict(windows=[dict(id="a", tokens=4), dict(id="b", tokens=4)])
    np.savez(
        tmp_path / "a.npz",
        ids=np.zeros((4, 2), np.int32),
        lp=np.full((4, 2), -1.0, np.float32),
        next_lp=np.zeros(4, np.float32),
        tokens=np.arange(4, dtype=np.int32),
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        stage.load_arm(tmp_path, manifest)
    np.savez(
        tmp_path / "b.npz",
        ids=np.zeros((400, 2), np.int32),
        lp=np.full((400, 2), -1.0, np.float32),
        next_lp=np.zeros(400, np.float32),
        tokens=np.arange(400, dtype=np.int32),
    )
    with pytest.raises(RuntimeError, match="positions"):
        stage.load_arm(tmp_path, manifest)
    np.savez(
        tmp_path / "b.npz",
        ids=np.zeros((4, 2), np.int32),
        lp=np.full((4, 2), -np.inf, np.float32),
        next_lp=np.zeros(4, np.float32),
        tokens=np.arange(4, dtype=np.int32),
    )
    with pytest.raises(ValueError, match="non-finite"):
        stage.load_arm(tmp_path, manifest)


def test_decode_windows_have_exactly_their_forced_steps(tmp_path):
    """Decode windows carry N positions, not the manifest's prompt length: the count is exact."""
    manifest = {"windows": [{"id": "w", "tokens": 8192}]}
    np.savez(
        tmp_path / "w.npz",
        ids=np.zeros((5, 2), np.int32),
        lp=np.full((5, 2), -1.0, np.float32),
        next_lp=np.zeros(5, np.float32),
        tokens=np.arange(5, dtype=np.int32),
    )
    assert "w" in stage.load_arm(tmp_path, manifest, decode_steps=5)
    with pytest.raises(RuntimeError, match="expected 6"):
        stage.load_arm(tmp_path, manifest, decode_steps=6)
    with pytest.raises(RuntimeError, match="expected 8192"):
        stage.load_arm(tmp_path, manifest)


def test_decode_cache_key_differs_from_prefill():
    a = stage.cache_key("base", "s", "m", {}, "c", "prefill")
    assert a != stage.cache_key("base", "s", "m", {}, "c", "decode128")


def test_arms_with_different_position_counts_fail_closed():
    a, b = one([1, 2], [0.5, 0.4]), window([[1, 2]] * 5, [[0.5, 0.4]] * 5)
    with pytest.raises(RuntimeError, match="positions"):
        metrics.summarize({"w": a}, {"w": b})


def test_capture_detects_the_architecture_and_fails_closed(tmp_path):
    from kldcap import capture

    for kind, arch in (
        ("qwen4_exp", "qwen4"),
        ("qwen3_5", "qwen3_5"),
        ("qwen3_5_moe", "qwen3_5"),
    ):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": kind}))
        assert capture.detect_arch(str(tmp_path)) == arch
    # every other model_type is the generic layer's (prefill capture included: 11-24, a dense qwen2 slice had no reference check)
    for kind in ("llama", "qwen2", "qwen3", "gemma3_text"):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": kind}))
        assert capture.detect_arch(str(tmp_path)) == "generic"
    (tmp_path / "config.json").write_text(json.dumps({}))
    with pytest.raises(RuntimeError, match="no hooks"):
        capture.detect_arch(str(tmp_path))


def test_reference_attention_stays_finite_when_the_last_row_ends_on_a_block_boundary():
    import mlx.core as mx
    from kldcap import capture

    if not mx.metal.is_available():
        pytest.skip("needs a GPU")
    rng = np.random.default_rng(0)
    rows, length = (
        64,
        2048,
    )  # the last row's query end (2048) is a multiple of 4 and equals the key count
    q = mx.array(rng.normal(size=(1, 24, rows, 256)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(1, 2, length, 256)).astype(np.float32)).astype(
        mx.bfloat16
    )
    ends = np.arange(length - rows + 1, length + 1, dtype=np.int32)
    blocks = np.full((1, rows, 512), -1, dtype=np.int32)
    for i, e in enumerate(ends):
        pick = rng.permutation(int(e) // 4)[:512]
        blocks[0, i, : len(pick)] = pick
    out = capture.reference_attend(
        q, k, k, mx.array(blocks), mx.array(ends[None]), 256**-0.5
    )
    assert np.isfinite(np.array(out.astype(mx.float32))).all()


def _arm(calls=None):
    w = window([[1, 2, 3]], [[0.5, 0.3, 0.1]])
    w.ref_calls = calls
    return {"w0": w}


def test_ref_without_engagement_fails_closed():
    """2026-11-08: the engine's sparse-prefill wrapper answered every call before the reference hook, so
    ref == base and the stage printed KLD 0.00000 as a PASS."""
    with pytest.raises(RuntimeError, match="ref not engaged"):
        stage.evaluate(_arm(None), _arm(), _arm(), 0.002, 0.003)
    with pytest.raises(RuntimeError, match="ref not engaged"):
        stage.evaluate(_arm(0), _arm(), _arm(), 0.002, 0.003)


def test_exactly_zero_kld_against_a_reference_is_not_a_pass():
    r = stage.evaluate(_arm(5), _arm(), _arm(), 0.002, 0.003)
    assert r["ref_attention_calls"] == 5 and not r["passed"]
    assert any("ref not engaged" in x for x in r["reasons"])


def test_engaged_ref_with_real_difference_passes():
    base = window([[1, 2, 3]], [[0.4, 0.3, 0.2]])
    r = stage.evaluate(_arm(5), {"w0": base}, {"w0": base}, 0.002, 0.003)
    assert r["passed"] and r["ref_vs_base"]["kld_mean"] > 0


def test_upcast_reference_counts_executed_calls_and_preserves_output_dtype(monkeypatch):
    from types import SimpleNamespace

    from kldcap.capture import upcast_attention

    class Array:
        def __init__(self, dtype):
            self.dtype = dtype

        def astype(self, dtype):
            return Array(dtype)

    calls = []

    def sdpa(q, k, v, **kwargs):
        calls.append((q.dtype, k.dtype, v.dtype, kwargs["mask"].dtype))
        return Array("fp32")

    mx = SimpleNamespace(
        array=Array,
        bool_="bool",
        float32="fp32",
        fast=SimpleNamespace(scaled_dot_product_attention=sdpa),
    )
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    count = [0]
    upcast_attention(count)
    assert count == [0]
    result = mx.fast.scaled_dot_product_attention(
        Array("bf16"), Array("bf16"), Array("bf16"), mask=Array("bf16")
    )
    assert calls == [("fp32", "fp32", "fp32", "fp32")]
    assert result.dtype == "bf16" and count == [1]


def test_detect_arch_is_generic_for_decode_capture_only(tmp_path):
    from kldcap import capture

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert capture.detect_arch(str(tmp_path), decode=True) == "generic"
    assert capture.detect_arch(str(tmp_path)) == "generic"  # prefill capture is generic too (install_generic_prefill)


def test_text_fast_path_decode_capture_records_teacher_forced_logprobs(
    tmp_path, monkeypatch
):
    """The generate_step tap forces the reference tokens and records, per step, the top-K log-probabilities of the
    distribution the model gives after the forced prefix (the arch-free decode capture)."""
    import importlib

    import mlx.core as mx
    import numpy as np
    from kldcap import capture
    from mlx_lm.models import llama

    from yunshu_engine.round_driver import driver as rd

    lm_generate = importlib.import_module("mlx_lm.generate")
    monkeypatch.setattr(lm_generate, "generate_step", lm_generate.generate_step)
    monkeypatch.setattr(rd.RoundDriver, "_logits", rd.RoundDriver._logits)
    monkeypatch.setattr(rd.RoundDriver, "_draw", rd.RoundDriver._draw)
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(0)
        model = llama.Model(
            llama.ModelArgs(
                model_type="llama",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=64,
                max_position_embeddings=512,
            )
        )
        mx.eval(model.parameters())
        prefix = [5 + (7 * i) % 50 for i in range(20)]
        forced = [9, 14, 33, 2, 41, 17]
        expect = tmp_path / "_current.json"
        expect.write_text(json.dumps(dict(wid="w0", forced=forced)))
        capture.install_decode("base", expect, tmp_path, [0])
        out = list(
            lm_generate.generate_step(
                mx.array(prefix), model, max_tokens=len(forced), sampler=None
            )
        )
        assert len(out) >= 1
        doc = np.load(tmp_path / "w0.npz")
        assert doc["tokens"].tolist() == forced[:-1]
        full = model(mx.array([prefix + forced[:-1]]))[0]
        for step in range(1, len(forced)):
            logits = full[len(prefix) + step - 1].astype(mx.float32)
            lp = logits - mx.logsumexp(logits)
            top = np.argsort(-np.array(lp), kind="stable")[: capture.K]
            # tiny random weights give near-ties: compare the distribution, not the order of ties
            assert len(set(doc["ids"][step - 1].tolist()) & set(top.tolist())) >= 28
            assert np.allclose(doc["lp"][step - 1], np.array(lp)[top], atol=2e-2)
            assert abs(doc["next_lp"][step - 1] - float(lp[forced[step]])) < 2e-2
    finally:
        mx.set_default_device(previous)


def test_capture_run_entry_point_takes_generic_arch_for_decode_only(
    tmp_path, monkeypatch
):
    """The capture CLI itself (not just detect_arch) must pass decode=True: a qwen2 checkpoint raised
    'no hooks' at the entry point in the real kld_decode job."""
    import argparse

    from kldcap import capture

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    monkeypatch.setattr(corpus, "load_texts", lambda: [])

    def args(steps):
        return argparse.Namespace(
            arm="base",
            model=str(tmp_path),
            cache_dir=str(tmp_path / "cache"),
            shard="0/1",
            env=[],
            decode_steps=steps,
            out=str(tmp_path / f"out{steps}.jsonl"),
        )

    capture.run(args(128))
    assert json.loads((tmp_path / "out128.jsonl").read_text().splitlines()[-1])[
        "complete"
    ]
    capture.run(args(0))  # prefill capture takes the generic arch as well
    assert json.loads((tmp_path / "out0.jsonl").read_text().splitlines()[-1])["complete"]


def test_hooked_server_argv_is_what_the_yunshu_cli_accepts():
    """The capture's server is `yunshu serve ...` behind the hooks: the argv after the ARM / ARCH words must parse as that command
    (an earlier build forgot the `serve` word and every capture job died at `No such option: -m`)."""
    from kldcap import capture
    from typer.testing import CliRunner

    from yunshu_cli import app

    argv = capture.serve_argv("base", "qwen4", "/m", {"YUNSHU_DRAFT": "off"})
    assert argv[argv.index("serve") + 1 : argv.index("serve") + 3] == ["base", "qwen4"]
    cli_args = argv[argv.index("serve") + 3 :]
    assert cli_args[0] == "serve" and cli_args[-1] == "--port" and "--set" in cli_args
    out = CliRunner().invoke(app, ["serve", "--help"]).output
    for flag in ("-m", "--host", "--port", "--set"):
        assert flag in out


def test_generic_prefill_capture_records_every_position_of_a_dense_text_model(tmp_path, monkeypatch):
    """11-24: kld_ref had no hooks for qwen2 / any dense model. The generic layer's own model calls (the prompt chunk, then the last
    prompt token) are tapped: the window holds the top-K log-probs of EVERY position, equal to one full forward of the model."""
    from types import SimpleNamespace

    import mlx.core as mx
    import numpy as np
    from kldcap import capture
    from mlx_lm.models import llama
    from mlx_lm.models.cache import make_prompt_cache

    from yunshu_engine.round_driver import driver as rd
    from yunshu_engine.round_driver import generic as gen

    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(0)
        model = llama.Model(
            llama.ModelArgs(
                model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                num_attention_heads=2, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64,
                max_position_embeddings=512,
            )
        )  # fmt: skip
        mx.eval(model.parameters())
        ids = [5 + (7 * i) % 50 for i in range(40)]
        row = SimpleNamespace(cache=make_prompt_cache(model))

        def fake_call(lm, row, tokens, **kw):
            return model(tokens, cache=row.cache)

        events = []
        monkeypatch.setattr(gen, "_call", fake_call)
        monkeypatch.setattr(rd.RoundDriver, "_prefill_step", lambda self, *a, **k: list(events))
        expect = tmp_path / "_current.json"
        expect.write_text(json.dumps(dict(wid="w0")))
        capture.install_generic_prefill("base", expect, tmp_path, [0])
        mx.eval(gen._call(None, row, mx.array(ids[:-1], dtype=mx.int32)[None]))  # the chunk
        mx.eval(gen._call(None, row, mx.array(ids[-1:], dtype=mx.int32)[None]))  # the last prompt token
        events.append(1)  # the first token left: the prompt phase is over
        rd.RoundDriver._prefill_step(None)
        full = model(mx.array(ids, dtype=mx.int32)[None])[0].astype(mx.float32)
        lp = full - mx.logsumexp(full, axis=-1, keepdims=True)
        win = np.load(tmp_path / "w0.npz")
        assert win["tokens"].tolist() == ids and win["lp"].shape == (len(ids), capture.K)
        top = mx.sort(lp, axis=-1)[:, -capture.K :][:, ::-1]
        np.testing.assert_allclose(win["lp"], np.array(top), atol=1e-4)
        assert not expect.exists()
        # a span that does not continue the recorded prompt (a restored prefix) writes nothing
        expect.write_text(json.dumps(dict(wid="w1")))
        events.clear()
        gen._call(None, row, mx.array(ids[:4], dtype=mx.int32)[None])
        events.append(1)
        rd.RoundDriver._prefill_step(None)
        assert not (tmp_path / "w1.npz").exists()
    finally:
        mx.set_default_device(previous)


def test_generic_prefill_capture_records_layer_major_spans_started_before_the_first_returns(tmp_path, monkeypatch):
    """GLM-5.3 (first KLD run, 11-26): layer-major prefill starts every span before the first one returns, so the cache offset at a span's
    start is not its prompt position and the window was marked bad ("the capture hook wrote no window"). Under layer-major the position is
    the tokens begun before the span; a first span on a restored prefix still fails closed."""
    from types import SimpleNamespace

    import mlx.core as mx
    import numpy as np
    from kldcap import capture

    from yunshu_engine import expert_stream
    from yunshu_engine.round_driver import driver as rd
    from yunshu_engine.round_driver import generic as gen

    ids = [5 + (7 * i) % 50 for i in range(40)]
    row = SimpleNamespace(cache=[SimpleNamespace(offset=0)])  # the layer-major cache has not advanced when each span begins
    events = []
    monkeypatch.setattr(gen, "_call", lambda lm, row, tokens, **kw: mx.zeros((1, tokens.shape[1], 8)))
    monkeypatch.setattr(rd.RoundDriver, "_prefill_step", lambda self, *a, **k: list(events))
    monkeypatch.setattr(expert_stream, "_RUN", object())
    expect = tmp_path / "_current.json"
    expect.write_text(json.dumps(dict(wid="w0")))
    capture.install_generic_prefill("base", expect, tmp_path, [0])
    for lo, hi in ((0, 16), (16, 32), (32, 39), (39, 40)):
        gen._call(None, row, mx.array(ids[lo:hi], dtype=mx.int32)[None])
    events.append(1)
    rd.RoundDriver._prefill_step(None)
    assert np.load(tmp_path / "w0.npz")["tokens"].tolist() == ids
    # a cache that exposes no offset (GLM's CacheList) is not a restored prefix
    expect.write_text(json.dumps(dict(wid="w2")))
    events.clear()
    nocache = SimpleNamespace(cache=[SimpleNamespace()])
    for lo, hi in ((0, 20), (20, 40)):
        gen._call(None, nocache, mx.array(ids[lo:hi], dtype=mx.int32)[None])
    events.append(1)
    rd.RoundDriver._prefill_step(None)
    assert (tmp_path / "w2.npz").exists()
    # a restored prefix: the first span begins on a cache that already holds tokens
    expect.write_text(json.dumps(dict(wid="w1")))
    events.clear()
    row.cache[0].offset = 16
    gen._call(None, row, mx.array(ids[16:32], dtype=mx.int32)[None])
    events.append(1)
    rd.RoundDriver._prefill_step(None)
    assert not (tmp_path / "w1.npz").exists()


def test_a_model_with_another_tokenizer_is_held_to_the_comparison_not_the_manifest_size(tmp_path):
    """11-24 (first real kld_ref on qwen2.5-3b): the corpus manifest is sized with the Flash-Next tokenizer, qwen2.5 cuts the 8192-token window into
    8428 positions and the stage reported INFRA 'expected 8192'. With ``any_tokenizer`` the manifest size is not asserted; the arms are compared
    with each other, and a mismatch between them still fails closed."""
    manifest = {"windows": [{"id": "w", "tokens": 8192}]}
    np.savez(
        tmp_path / "w.npz",
        ids=np.zeros((8428, 2), np.int32),
        lp=np.full((8428, 2), -1.0, np.float32),
        next_lp=np.zeros(8428, np.float32),
        tokens=np.arange(8428, dtype=np.int32),
    )
    with pytest.raises(RuntimeError, match="expected 8192"):
        stage.load_arm(tmp_path, manifest)
    assert stage.load_arm(tmp_path, manifest, any_tokenizer=True)["w"].ids.shape[0] == 8428
    short = tmp_path / "short"
    short.mkdir()
    np.savez(
        short / "w.npz",
        ids=np.zeros((8400, 2), np.int32),
        lp=np.full((8400, 2), -1.0, np.float32),
        next_lp=np.zeros(8400, np.float32),
        tokens=np.arange(8400, dtype=np.int32),
    )
    a = stage.load_arm(tmp_path, manifest, any_tokenizer=True)["w"]
    b = stage.load_arm(short, manifest, any_tokenizer=True)["w"]
    with pytest.raises(RuntimeError, match="positions"):
        metrics.summarize({"w": a}, {"w": b})
