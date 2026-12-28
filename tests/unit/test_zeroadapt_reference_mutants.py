"""The reference cell must catch real numerics bugs and only those.

``compare`` rule (tests/support/zeroadapt_reference.py): same greedy token at every step and each top-5 log-probability within
``1e-3 + 1e-4 * |lp|`` of stock's; a different token fails unless the step is a declared near-tie; decoded text is informational.

Fast cases pin the rule on fabricated step lists. The mutant cases serve a tiny llama through the real gateway, damage the ENGINE's model in
place after load (stock mlx-vlm loads its own clean copy from the directory), and run the cell: each mutant must fail it, the clean model passes."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from tests.support import zeroadapt_reference as ref  # noqa: E402

# one worker runs every model-loading test (xdist_group): eight workers on the 36 GB M3
# helper exhaust the Metal working set when these pile up ("only 0.00 GiB of the Metal
# working set is free", the suite failures of 12-13/12-14); needs --dist loadgroup (addopts)
pytestmark = pytest.mark.xdist_group("metal-serve")

TOPS = [[-1.0, -2.0, -3.0, -4.0, -5.0], [-1.5, -2.5, -3.5, -4.5, -5.5]]

# Arrays kept alive by an earlier case in this process; a leftover here is what the admission gate then counts.
_LEFTOVER: list = []


def release_metal_state() -> None:
    """Drop this process's freed MLX buffers and cycles so one case's memory cannot make the next case's admission refuse."""
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


@pytest.fixture(autouse=True)
def _metal_state_released():
    release_metal_state()
    yield
    release_metal_state()


@pytest.fixture(autouse=True)
def _device_info_put_back(monkeypatch):
    """``stock_steps`` gives the CPU device a working-set size by replacing ``device_info``; no later test sees that."""
    import mlx.core as mx

    for owner in (mx, getattr(mx, "metal", None)):
        if hasattr(owner, "device_info"):
            monkeypatch.setattr(owner, "device_info", owner.device_info)


def _gib(n) -> str:
    return "n/a" if n is None else f"{int(n) / (1 << 30):.2f} GiB"


def metal_numbers() -> str:
    """The raw numbers the admission gate compares, for a refusal message."""
    import mlx.core as mx

    from yunshu_engine import memory_admission as ma

    return (
        f"limit={_gib(ma.gate_limit(None, ma.working_set_bytes()))} "
        f"active={_gib(mx.get_active_memory())} cache={_gib(mx.get_cache_memory())} "
        f"footprint={_gib(ma.process_footprint())}"
    )


def test_marker_tokens_only_in_the_text_pass():
    assert (
        ref.compare(
            "<think> ok",
            TOPS,
            "ok",
            TOPS,
            ref_tokens=["<think>", "ok"],
            eng_tokens=["", "ok"],
        )
        is None
    )
    assert (
        ref.compare(
            "a b", TOPS, "a  b", TOPS, ref_tokens=["a", "b"], eng_tokens=["a", "b"]
        )
        is None
    )


def test_a_different_token_fails_even_when_the_log_probabilities_agree():
    why = ref.compare(
        "a b", TOPS, "a c", TOPS, ref_tokens=["a", "b"], eng_tokens=["a", "c"]
    )
    assert why and "different token" in why


def test_a_different_token_at_a_declared_near_tie_passes():
    tie = [[-1.0, -1.0005, -3.0, -4.0, -5.0], TOPS[1]]
    assert (
        ref.compare(
            "a b", tie, "c b", tie, ref_tokens=["a", "b"], eng_tokens=["c", "b"]
        )
        is None
    )


def test_log_probabilities_outside_the_tolerance_fail_inside_pass():
    inside = [[v + 0.0008 for v in TOPS[0]], TOPS[1]]
    outside = [[v + 0.02 for v in TOPS[0]], TOPS[1]]
    assert (
        ref.compare("a", TOPS, "a", inside, ref_tokens=["a"], eng_tokens=["a"]) is None
    )
    assert ref.compare("a", TOPS, "a", outside, ref_tokens=["a"], eng_tokens=["a"])


def test_relative_part_of_the_tolerance():
    big = [[-10.0, -11.0, -12.0, -13.0, -14.0]]
    assert (
        ref.compare(
            "a",
            big,
            "a",
            [[-10.0015, -11.0, -12.0, -13.0, -14.0]],
            ref_tokens=["a"],
            eng_tokens=["a"],
        )
        is None
    )
    assert ref.compare(
        "a",
        big,
        "a",
        [[-10.0035, -11.0, -12.0, -13.0, -14.0]],
        ref_tokens=["a"],
        eng_tokens=["a"],
    )


# --- engine mutants ---------------------------------------------------------------------------------------------------------------------


from tests.support import zeroadapt_mutants as mutants  # noqa: E402
from tests.support.cpu_models import qwen_vocab_gguf  # noqa: E402

_damage_scale, _damage_rope, _damage_norm = (
    mutants.damage_scale,
    mutants.damage_rope,
    mutants.damage_norm,
)


needs_gguf = pytest.mark.skipif(
    qwen_vocab_gguf() is None,
    reason="Qwen vocab GGUF absent: run `python -m tests.support.cpu_models`",
)


def _run(damage):
    import mlx.core as mx
    import mlx.nn as nn

    from tests.support import zeroadapt_census as census
    from tests.support.cpu_serve import serve

    mx.set_default_device(mx.cpu)
    out = Path(tempfile.mkdtemp(prefix="zeroadapt-mutant-")) / "llama"
    assert census.build("llama", out) is None
    try:
        with serve(out) as (client, engine):
            if damage is not None:
                body = mutants._body(engine)
                damage(body.layers, nn, mx, body=body)
            return ref.reference_cell(client, out, ref.prompts_text(), engine=engine)
    except Exception as exc:
        if "of the Metal working set is free" in str(exc):
            raise RuntimeError(f"{exc} | {metal_numbers()}") from exc
        raise


@pytest.mark.gpu
def test_the_cleanup_releases_memory_left_by_an_earlier_case():
    import mlx.core as mx

    # Engine loads can disable the allocator cache. This regression explicitly
    # exercises a cached leftover, independent of a previous file's cache limit.
    with mx.stream(mx.gpu):
        previous = mx.set_cache_limit(128 << 20)
        try:
            _check_cleanup_releases_cached_memory(mx)
        finally:
            mx.set_cache_limit(previous)


def _check_cleanup_releases_cached_memory(mx):
    # 64 MiB float32, kept alive by this module
    _LEFTOVER.append(mx.ones((1024, 1024, 16)))
    mx.eval(_LEFTOVER[-1])
    # freed, but MLX keeps the buffer in its cache once the stream has finished with it
    _LEFTOVER.clear()
    mx.synchronize()
    cached = mx.get_cache_memory()
    assert cached >= 32 << 20, metal_numbers()
    release_metal_state()
    assert mx.get_cache_memory() < cached // 2, metal_numbers()


@needs_gguf
def test_the_clean_engine_passes_the_cell():
    status, why = _run(None)
    assert status == "pass", why
    print("clean engine:", why)


@needs_gguf
@pytest.mark.parametrize(
    "damage",
    [_damage_scale, _damage_rope, _damage_norm],
    ids=["scale-1pct", "rope-base", "dropped-norm"],
)
def test_each_mutant_fails_the_cell(damage):
    status, why = _run(damage)
    print("mutant:", status, why)
    assert status == "fail", (status, why)


def test_a_half_precision_checkpoint_is_compared_in_a_float32_copy_with_the_tight_tolerance(
    tmp_path,
):
    import json

    import mlx.core as mx

    from tests.support import zeroadapt_mutants as mutants

    src = tmp_path / "m"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"torch_dtype": "bfloat16", "text_config": {"dtype": "bfloat16"}})
    )
    mx.save_safetensors(
        str(src / "model.safetensors"),
        {
            "a.weight": mx.ones((4, 4), dtype=mx.bfloat16),
            "n.weight": mx.ones((4,), dtype=mx.bfloat16),
        },
    )
    copy = mutants.fp32_copy(src)
    assert copy is not None
    loaded = mx.load(str(copy / "model.safetensors"))
    assert all(w.dtype == mx.float32 for w in loaded.values())
    cfg = json.loads((copy / "config.json").read_text())
    assert cfg["torch_dtype"] == "float32" and cfg["text_config"]["dtype"] == "float32"
    # a quantized checkpoint (packed integer weights) cannot be cast: no copy
    q = tmp_path / "q"
    q.mkdir()
    (q / "config.json").write_text("{}")
    mx.save_safetensors(
        str(q / "model.safetensors"), {"a.weight": mx.zeros((4, 4), dtype=mx.uint32)}
    )
    assert mutants.fp32_copy(q) is None


def test_the_cpu_device_working_set_scales_with_host_memory_not_a_fixed_figure(
    monkeypatch,
):
    from tests.support import zeroadapt_reference as zr
    from yunshu_engine import memory_admission as ma

    monkeypatch.setattr(ma, "total_memory_bytes", lambda: 36 << 30)
    assert zr._cpu_working_set_bytes() == 27 << 30
