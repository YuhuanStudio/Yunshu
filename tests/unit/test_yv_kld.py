"""yv kld stage: metric math, cache key, manifest, fail-closed behaviour (CPU)."""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from verify.kld import corpus, metrics, stage  # noqa: E402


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


def test_suite_and_decode_mode():
    from verify import stages, suites

    assert suites.parse_suite("kld")["stages"] == ["kld"]
    dec = suites.parse_suite("kld-decode")
    assert dec["stages"] == ["kld_decode"] and stages._kld_decode_steps(dec) == 128
    assert "kld_decode" in stages.STAGE_FUNCS and "kld_decode" not in suites.LADDER
    assert stages._kld_decode_steps({}) == 128
    assert stages._kld_decode_steps({"kld_decode": True}) == 128
    assert stages._kld_decode_steps({"kld_decode": 64}) == 64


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
    from verify.kld import capture

    for kind, arch in (
        ("qwen4_exp", "qwen4"),
        ("qwen3_5", "qwen3_5"),
        ("qwen3_5_moe", "qwen3_5"),
    ):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": kind}))
        assert capture.detect_arch(str(tmp_path)) == arch
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    with pytest.raises(RuntimeError, match="no hooks"):
        capture.detect_arch(str(tmp_path))


def test_reference_attention_stays_finite_when_the_last_row_ends_on_a_block_boundary():
    import mlx.core as mx
    from verify.kld import capture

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


def test_capture_rewrites_the_module_form_server_command():
    """The harness starts `<python> -m <cli module> serve ...`; only the legacy script name was
    rewritten, so no capture hook was installed and every window failed 'wrote no window'."""
    from verify.kld import capture

    for cmd in (
        ["/venv/bin/python", "-m", "yunshu_cli", "serve", "--port", "1"],
        ["/venv/bin/yunshu", "serve", "--port", "1"],
    ):
        out = capture.serve_command(cmd, "base", "qwen4_exp")
        assert out[1].endswith("capture.py") and out[2:5] == [
            "serve",
            "base",
            "qwen4_exp",
        ]
        assert out[5:] == ["serve", "--port", "1"]
    other = ["/venv/bin/python", "-m", "other"]
    assert capture.serve_command(other, "base", "qwen4_exp") == other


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


def test_per_change_suites_never_run_counted_question_mmlu():
    """User 10-28/10-30: a change is judged by identity / KLD / golden, not by MMLU question
    counts (slow, noisy); MMLU-Pro is release-only. `quick` still carried mmlu_n 200 until
    2026-11-09 and the lead queued it for eight families."""
    from verify import suites

    release_only = {"full", "evals", "quality-think"}  # release runs only
    for name, suite in suites.SUITES.items():
        if name in release_only or "quality" not in suite.get("stages", []):
            continue
        pytest.fail(f"suite {name!r} runs the MMLU quality stage per change")
    for name in ("quick", "prefill", "scheduler"):
        assert "kld" in suites.SUITES[name]["stages"]


def test_kld_stage_is_not_applicable_to_a_family_without_capture_hooks(tmp_path):
    from types import SimpleNamespace

    from verify import stages

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    logged = []
    ctx = SimpleNamespace(
        model=str(tmp_path),
        suite={},
        exe=SimpleNamespace(jobs=[]),
        run=SimpleNamespace(append=lambda name, ev: logged.append(ev)),
    )
    res = stages.stage_kld(ctx)
    assert res.passed and res.numbers == {"applicable": False}
    assert "gemma4" in res.reasons[0] and logged[0]["status"] == "PASS"


def test_capture_preserves_candidate_python():
    from verify.kld import capture

    command = ["/candidate/bin/python", "-m", "yunshu_cli", "serve", "--port", "18991"]
    rewritten = capture.serve_command(command, "cand", "qwen3_5")
    assert rewritten[0] == command[0]
    assert rewritten[2:5] == ["serve", "cand", "qwen3_5"]


def test_kld_cell_uses_candidate_python(tmp_path):
    from types import SimpleNamespace

    from verify import stages

    selected = []

    def arm_python(fallback):
        selected.append(fallback)
        return "/candidate/bin/python"

    ctx = SimpleNamespace(
        tree=lambda arm: SimpleNamespace(path=tmp_path, python=arm_python),
        run=SimpleNamespace(path=tmp_path),
        py="/controller/bin/python",
        model="/model",
        suite={},
    )
    cell = stages._kld_cell(ctx, "cand", "cand", "cand-0", tmp_path, "0/1", {}, 65)
    assert selected == [ctx.py]
    assert cell.argv[cell.argv.index("-m") - 1] == "/candidate/bin/python"


def test_kld_family_check_works_in_the_yv_controller_without_the_engine_on_sys_path(
    tmp_path,
):
    """yv runs on a plain interpreter (no venv site-packages, no repo python/ on sys.path); the
    stage's family check imported yunshu_engine and every kld stage raised ModuleNotFoundError
    (2026-11-10, deps-fix-16 INFRA_ERROR)."""
    import subprocess

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    code = (
        "import sys; sys.path.insert(0, {!r})\n"
        "from types import SimpleNamespace\n"
        "from verify import stages\n"
        "ctx = SimpleNamespace(model={!r}, suite={{}}, exe=SimpleNamespace(jobs=[]),"
        " run=SimpleNamespace(append=lambda n, e: None))\n"
        "print(stages.stage_kld(ctx).numbers)\n"
    ).format(str(root / "scripts"), str(tmp_path))
    out = subprocess.run(
        [sys.executable, "-S", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "'applicable': False" in out.stdout


def test_upcast_reference_counts_executed_calls_and_preserves_output_dtype(monkeypatch):
    from types import SimpleNamespace

    from verify.kld.capture import upcast_attention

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
    from verify.kld import capture

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert capture.detect_arch(str(tmp_path), decode=True) == "generic"
    with pytest.raises(RuntimeError, match="no hooks"):
        capture.detect_arch(str(tmp_path))


def test_text_fast_path_decode_capture_records_teacher_forced_logprobs(
    tmp_path, monkeypatch
):
    """The generate_step tap forces the reference tokens and records, per step, the top-K log-probabilities of the
    distribution the model gives after the forced prefix (the arch-free decode capture)."""
    import importlib

    import mlx.core as mx
    import numpy as np
    from mlx_lm.models import llama
    from verify.kld import capture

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

    from verify.kld import capture

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    monkeypatch.setattr(corpus, "load_texts", lambda: [])
    monkeypatch.setitem(sys.modules, "tfbench", type(sys)("tfbench"))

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

    monkeypatch.delenv("TFB_SKIP_ENGAGED", raising=False)
    capture.run(args(128))
    assert os.environ.get("TFB_SKIP_ENGAGED") == "1"
    assert json.loads((tmp_path / "out128.jsonl").read_text().splitlines()[-1])[
        "complete"
    ]
    with pytest.raises(RuntimeError, match="no hooks"):
        capture.run(args(0))
