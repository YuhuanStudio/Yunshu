"""L-B-3 (PU-5): the MTP heads and their three loaders are different plans for different drafters.

- ``arch/qwen35/mtp.MTPHead`` is the packed head: one ``_forward`` over SEVERAL rows' caches (packed projections, per-row slots, row-invariant lane
  matmul); ``round_driver/mtp_head.MtpHead`` is the generic head: one row's ``HeadSession`` through the upstream drafter module (``feed``), proposed
  into the generic layer's window loop by ``MtpDrafter`` (an ``NgramDrafter``).
- The loaders build different drafter classes with different rules: ``_load_drafter_in_memory`` (Qwen3.5: mlx-vlm's Qwen3_5MTPDraftModel, quantization read
  from the config, an error without it), ``qwen4.mtp.load_native_head`` (Flash-Next: its own drafter class, norm normalisation, quantization geometry
  INFERRED from the tensor shapes because mixed packs describe their head wrongly), ``MtpHead.load`` (generic: the family's declared drafter module,
  one-layer head only, a memory-room check). None calls another."""

import ast
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python" / "yunshu_engine"


def _tree(rel: str) -> ast.Module:
    return ast.parse((PY / rel).read_text())


def _find(rel: str, name: str):
    for n in ast.walk(_tree(rel)):
        if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name:
            return n
    raise AssertionError(name)


def test_packed_head_runs_many_rows_the_generic_head_one_session():
    packed = _find("arch/qwen35/mtp.py", "MTPHead")
    fwd = next(
        m
        for m in packed.body
        if isinstance(m, ast.FunctionDef) and m.name == "_forward"
    )
    assert [a.arg for a in fwd.args.args][:3] == ["self", "caches", "tokens"]
    assert "Slots(" in ast.unparse(packed)
    generic = _find("round_driver/mtp_head.py", "MtpHead")
    feed = next(
        m for m in generic.body if isinstance(m, ast.FunctionDef) and m.name == "feed"
    )
    assert [a.arg for a in feed.args.args][:2] == ["self", "sess"]
    assert "Slots(" not in ast.unparse(generic)
    drafter = _find("round_driver/mtp_head.py", "MtpDrafter")
    assert [ast.unparse(b) for b in drafter.bases] == ["NgramDrafter"]


def test_the_three_loaders_have_their_own_rules():
    qwen35 = ast.unparse(_find("arch/qwen35/mlxvlm_mtp.py", "_load_drafter_in_memory"))
    assert (
        "Qwen3_5MTPDraftModel" in qwen35
        and "Quantized MTP head has no quantization config" in qwen35
    )
    qwen4 = ast.unparse(_find("arch/qwen4/mtp.py", "load_native_head"))
    assert (
        "qwen4_drafter_classes" in qwen4
        and "Unsupported Qwen4 MTP quantization geometry" in qwen4
        and "normalize(" in qwen4
    )
    generic = ast.unparse(_find("round_driver/mtp_head.py", "MtpHead"))
    assert "only a one-layer head" in generic and "room_bytes" in generic


def test_no_loader_calls_another():
    names = {"_load_drafter_in_memory", "load_native_head", "load_head"}
    for rel, own in (
        ("arch/qwen35/mlxvlm_mtp.py", "_load_drafter_in_memory"),
        ("arch/qwen4/mtp.py", "load_native_head"),
    ):
        fn = _find(rel, own)
        called = {
            c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
            for c in ast.walk(fn)
            if isinstance(c, ast.Call)
        }
        assert not (called & (names - {own})), (own, called & names)
