"""MS-058: the fast kernels' shape / dtype / quant eligibility is one registry (kernels.select), and its answers did not move.

Three guards. (1) The decision tables recorded on the base commit (``tests/fixtures/eligibility``, written by
``scripts/research/elig_oracle.py record`` on 27B, Flash-Next and a generic checkpoint through a real engine, plus a synthetic sweep around every
threshold) replay identically on the current tree. (2) A decline of every migrated op is counted with its reason in the one place. (3) No new private
``eligible`` / ``supported`` / ``ready`` function appears under ``kernels/`` or ``arch/*/kernels`` without being routed through ``select`` or carrying a
reasoned entry below."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

import mlx.core as mx  # noqa: E402

from yunshu_engine.kernels import select  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = sorted((ROOT / "tests" / "fixtures" / "eligibility").glob("*.json"))


def _oracle():
    spec = importlib.util.spec_from_file_location(
        "elig_oracle", ROOT / "scripts" / "research" / "elig_oracle.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ORACLE = _oracle()


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
def test_recorded_decision_table_replays_identically(path: Path) -> None:
    import json

    table = json.loads(path.read_text())
    assert table["rebuild_mismatches"] == []
    # Flash-Next and the generic VLM paths consult none of the migrated predicates (their tables are empty: that is the recorded fact)
    assert ORACLE.replay(table) == []


def test_fixtures_cover_the_three_families_and_the_sweep() -> None:
    import json

    names = {p.stem for p in FIXTURES}
    assert {"qwen3.8-27b", "qwen3.8-flash-next", "generic-qwen2.5-7b"} <= names
    tables = [json.loads(p.read_text()) for p in FIXTURES]
    assert any(t["sweep"] for t in tables)
    assert sum(len(v) for t in tables for v in t["live"].values()) > 100, (
        "the recorded live rows (27B group / swiglu, the 3B row-exact) must be present"
    )
    for t in tables:
        assert t["rebuild_mismatches"] == []
        assert '"execution_device"' not in json.dumps(t), (
            "gpuq stamps its metadata into --out json at every level: strip it"
        )


def _declines() -> dict:
    return select.declines()


def _bump(op: str, impl: str, reason: str, call) -> None:
    before = _declines().get((op, impl, reason), 0)
    assert not call()
    assert _declines().get((op, impl, reason), 0) == before + 1, (op, impl, reason)


def test_verify_qmm_declines_are_counted_with_their_reason() -> None:
    bf16 = mx.bfloat16

    def ask(impl, m, k, n, dtype):
        return select.accepts("verify.qmm", impl, (m, k, n), dtype, (4, 64))

    _bump("verify.qmm", "sg8", "rows", lambda: ask("sg8", 2, 5120, 4096, bf16))
    _bump("verify.qmm", "sg8", "n-small", lambda: ask("sg8", 4, 5120, 512, bf16))
    _bump("verify.qmm", "mma", "rows", lambda: ask("mma", 30, 5120, 17408, bf16))
    _bump("verify.qmm", "vk", "n-small", lambda: ask("vk", 4, 5120, 4096, bf16))
    _bump("verify.qmm", "vk", "dtype", lambda: ask("vk", 4, 5120, 17408, mx.float32))
    norm = ORACLE.nn.RMSNorm.__new__(ORACLE.nn.RMSNorm)
    ORACLE.nn.Module.__init__(norm)
    dict.__setitem__(norm, "weight", ORACLE.Arr((2048,), bf16))
    a = ORACLE.Arr((3, 2048), bf16)
    _bump(
        "verify.add_rms",
        "fused",
        "width",
        lambda: select.accepts(
            "verify.add_rms", "fused", a.shape, a.dtype, None, b=a, norm=norm
        ),
    )


def test_row_exact_declines_are_counted_with_their_reason() -> None:
    from yunshu_engine.kernels.omlx import row_exact_qmv as rq

    lin = ORACLE.r_linear(ORACLE._ql(1024, 128, 4, 64, "affine", "bf16", "bf16", False))
    x = ORACLE.Arr((3, 128), mx.bfloat16)
    op = f"qmv.row.{rq.VARIANT}"
    _bump(
        op,
        "kernel",
        "quad-k",
        lambda: select.accepts(op, "kernel", x.shape, x.dtype, None, linear=lin),
    )
    assert select.accepts(op, "quad-linear", x.shape, x.dtype, None, linear=lin)
    assert not select.accepts(
        op, "quad", (128,), mx.bfloat16, (4, 64, "affine", False, mx.bfloat16)
    )
    assert _declines()[(f"qmv.row.{rq.VARIANT}", "quad", "biases")] >= 1


def test_the_other_migrated_ops_count_their_declines() -> None:
    from yunshu_engine.kernels import int_code_linear  # noqa: F401  (registers linear.int_code)
    from yunshu_engine.kernels.omlx import (  # noqa: F401  (register their rules)
        moe_verify_gather,
        packed_linear,
        verify_sdpa_split,
    )

    q8 = ORACLE.r_linear(ORACLE._ql(1024, 512, 8, 64, "affine", "bf16", "bf16", False))
    _bump(
        "linear.packed",
        "q4g64",
        "bits",
        lambda: select.accepts("linear.packed", "q4g64", (), None, None, linear=q8),
    )
    assert select.accepts("linear.int_code", "tile", (), None, None, linear=q8)
    q4 = ORACLE.r_linear(ORACLE._ql(1024, 512, 4, 64, "affine", "bf16", "bf16", False))
    _bump(
        "linear.int_code",
        "tile",
        "bits",
        lambda: select.accepts("linear.int_code", "tile", (), None, None, linear=q4),
    )
    sw = ORACLE.r_linear(
        ORACLE._ql(1024, 512, 4, 64, "affine", "bf16", "bf16", True, switch=True),
        ORACLE.nn.Module,
    )
    _bump(
        "moe.verify_gather",
        "switch",
        "bias",
        lambda: select.accepts(
            "moe.verify_gather", "switch", (), mx.bfloat16, None, linear=sw
        ),
    )
    q = ORACLE.Arr((1, 24, 4, 256), mx.bfloat16)
    k = ORACLE.Arr((1, 4, 100, 128), mx.bfloat16)
    before = _declines().get(("verify.sdpa", "split", "head-dim"), 0)
    assert verify_sdpa_split._eligible(q, k, None) == 0
    assert _declines()[("verify.sdpa", "split", "head-dim")] == before + 1


def test_one_query_row_is_a_stock_call_not_a_decline() -> None:
    from yunshu_engine.kernels.omlx import verify_sdpa_split

    q = ORACLE.Arr((1, 24, 1, 256), mx.bfloat16)
    k = ORACLE.Arr((1, 4, 100, 256), mx.bfloat16)
    before = dict(_declines())
    assert verify_sdpa_split._eligible(q, k, None) == 0
    assert _declines() == before


def test_a_row_exact_quad_k_is_the_declared_reason_in_the_q4_tree_too() -> None:
    from yunshu_engine.kernels.omlx_q4 import row_exact_qmv as rq4

    assert rq4.VARIANT == "q4"
    lin = ORACLE.r_linear(ORACLE._ql(1024, 128, 4, 64, "affine", "bf16", "bf16", False))
    x = ORACLE.Arr((3, 128), mx.bfloat16)
    # q4: the stock one-row call takes the qmv traversal at every K
    assert select.accepts("qmv.row.q4", "kernel", x.shape, x.dtype, None, linear=lin)
    assert not select.accepts(
        "qmv.row.q4", "quad-linear", x.shape, x.dtype, None, linear=lin
    )
    assert _declines()[("qmv.row.q4", "quad-linear", "variant")] >= 1


# ── (3) no new private predicate ───────────────────────────────────────────────────────────────────────────────

_PREDICATE = re.compile(r"(^|_)(eligible|supported|ready|usable)(_|$)")

# Predicates under kernels/ and arch/*/kernels that are NOT shape / dtype / quant rules over (op, shape, dtype, quant, device). Each states why.
UNROUTED = {
    "arch/qwen4/kernels/qsa_sparse_prefill.py:eligible_segments": "array-object predicate of the two-segment variant of the tensor-unit QSA prefill kernel (sibling of eligible above): shape and dtype of the prefix and tail K/V; migrates with that line's block rows",
    "arch/qwen4/kernels/omlx_decode.py:decode_hc_eligible": "pure shape and bit-width check of the oMLX HC decode kernels (rows, streams, lowrank, bits); ported verbatim, other owner",
    "arch/qwen4/kernels/omlx_decode.py:hc_rows_eligible": "row-count cap of the oMLX HC kernels (HC_MAX_ROWS); a shape check, not a device rule",
    "arch/qwen4/kernels/omlx_decode.py:softmax_topk_eligible": "array-object predicate of the oMLX router top-k kernel (logits shape and dtype)",
    "arch/qwen4/kernels/hc_prefill.py:_eligible": "per-model layout check of the hyper-connection projections (cached by module id) plus DeviceCaps; fused-prefill family kernel, other owner",
    "arch/qwen4/kernels/qsa_sparse_prefill.py:eligible": "Flash-Next kernel (PERF-FN / MODM-A files): array-object predicate; migrates with that line's block rows",
    "arch/qwen4/kernels/qsa_zen_select.py:eligible": "QSA indexer kernel (sibling of qsa_sparse_prefill above): array-object predicate over the query and pooled-key objects and the row's top-k; migrates with that line's block rows",
    "arch/qwen4/kernels/qsa_sparse_prefill.py:ready": "reads DeviceCaps.m5_fragments (the hardware answer is already derived once in gpu_probe)",
    "arch/qwen4/kernels/qwen4_attn_prologue.py:usable": "Flash-Next kernel: attention-module object predicate (rope / position-id objects); other owner",
    "arch/qwen4/kernels/tf_hc_forward.py:eligible": "per-model plan cache over the HC modules' weights, decided once per model; other owner",
    "kernels/attn_prefill.py:supported_device": "pure DeviceCaps read (nax_prefill.m5_class and mlx_supported)",
    "kernels/gdn_prefill.py:supported": "closure installed on the model (batch-invariant decode flag), not a kernel rule",
    "kernels/lane_virtual.py:_eligible": "asks the lane's certified schedule table (process state: gpu_probe.certified), not a shape rule",
    "kernels/nax_prefill.py:mlx_supported": "pure DeviceCaps read",
    "kernels/omlx/gdn_prework.py:_qwen35_decode_eligible": "module + ArraysCache object state (speculation transaction, default device); MODM-A GDN block rows",
    "kernels/omlx/gdn_verify_fused.py:deferred_states_ready": "cache speculation-transaction state, not a shape rule",
    "kernels/omlx/gdn_verify_fused.py:fused_eligible": "cache speculation-transaction state plus the installed flag; MODM-A GDN block rows",
    "kernels/omlx/verify_sdpa_split.py:_gqa_ready": "runs a GPU self-test once (process state), not a shape rule",
    "kernels/omlx_q4/gdn_prework.py:_qwen4_batch_decode_state_eligible": "cache state of the Flash-Next GDN prework (PERF-FN)",
    "kernels/omlx_q4/gdn_prework.py:_qwen4_decode_dynamic_eligible": "cache / input state of the Flash-Next GDN prework (PERF-FN)",
    "kernels/omlx_q4/gdn_prework.py:_qwen4_decode_state_eligible": "cache state of the Flash-Next GDN prework (PERF-FN)",
    "kernels/omlx_q4/gdn_prework.py:_qwen4_decode_static_eligible": "per-module static check of the Flash-Next GDN prework (PERF-FN)",
    "kernels/omlx_q4/gdn_prework.py:_qwen4_prefill_eligible": "module + cache state of the Flash-Next GDN prework (PERF-FN)",
    "kernels/omlx_q4/gdn_prework.py:_qwen4_verify_state_eligible": "cache state of the Flash-Next GDN prework (PERF-FN)",
    "kernels/preempt.py:supported": "reports whether the patch is installed",
    "kernels/ragged_attention.py:tile_ready": "gpu_probe.certified self-test result (process state)",
    "kernels/row_lockstep.py:eligible": "module-object predicate in MODM-B's lockstep files",
    "kernels/row_lockstep.py:quantized_eligible": "module-object predicate in MODM-B's lockstep files",
    "kernels/row_lockstep.py:switch_eligible": "module-object predicate in MODM-B's lockstep files",
    "kernels/tensorfold/lane_qmm.py:_ready": "gpu_probe.certified self-test result (process state)",
    "kernels/tensorfold/lane_qmm.py:ready": "gpu_probe.certified self-test result (process state)",
}


def _predicates() -> dict[str, bool]:
    found: dict[str, bool] = {}
    base = ROOT / "python" / "yunshu_engine"
    paths = [
        *sorted((base / "kernels").rglob("*.py")),
        *sorted((base / "arch").rglob("kernels/**/*.py")),
    ]
    for path in paths:
        text = path.read_text()
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.FunctionDef)
                and _PREDICATE.search(node.name)
                and not node.name.endswith("_rule")
            ):
                source = ast.get_source_segment(text, node) or ""
                found[f"{path.relative_to(base).as_posix()}:{node.name}"] = (
                    "select.accepts(" in source or "select.select(" in source
                )
    return found


def test_no_private_eligibility_predicate_outside_the_registry() -> None:
    found = _predicates()
    new = sorted(k for k, routed in found.items() if not routed and k not in UNROUTED)
    assert not new, (
        f"route these through kernels.select (register a rule, call select.accepts) or add a reasoned UNROUTED entry: {new}"
    )
    stale = sorted(k for k in UNROUTED if k not in found or found[k])
    assert not stale, (
        f"UNROUTED entries that no longer exist or are routed now: {stale}"
    )


# ── (4) every select.accepts call site asks a registered (op, impl) ─────────────────────────────────────────────


def _accepts_sites() -> list[tuple[str, str, str, int]]:
    """(module path, op literal or "_OP", impl literal, line) of every ``select.accepts(op, impl, ...)`` call under python/yunshu_engine."""
    base = ROOT / "python" / "yunshu_engine"
    sites = []
    for path in sorted(base.rglob("*.py")):
        if path.name == "select.py":
            continue
        text = path.read_text()
        if "select.accepts(" not in text:
            continue
        rel = (
            path.relative_to(ROOT / "python")
            .with_suffix("")
            .as_posix()
            .replace("/", ".")
        )
        for node in ast.walk(ast.parse(text)):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "accepts"
            ):
                continue
            if not (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "select"
                and len(node.args) >= 2
            ):
                continue
            op, impl = node.args[0], node.args[1]
            assert isinstance(impl, ast.Constant) and isinstance(impl.value, str), (
                f"{rel}:{node.lineno}: impl must be a literal"
            )
            if isinstance(op, ast.Constant) and isinstance(op.value, str):
                sites.append((rel, op.value, impl.value, node.lineno))
            else:
                assert isinstance(op, ast.Name) and op.id == "_OP", (
                    f"{rel}:{node.lineno}: op must be a literal or the module's _OP"
                )
                sites.append((rel, "_OP", impl.value, node.lineno))
    return sites


def test_every_select_accepts_call_site_queries_a_registered_rule() -> None:
    import importlib

    sites = _accepts_sites()
    assert len(sites) >= 25, "the scan found too few call sites"
    unregistered = []
    for rel, op, impl, line in sites:
        module = importlib.import_module(rel)
        ops = [module._OP] if op == "_OP" else [op]
        if op == "_OP" and rel.endswith("omlx.row_exact_qmv"):
            ops.append(
                importlib.import_module(
                    "yunshu_engine.kernels.omlx_q4.row_exact_qmv"
                )._OP
            )
        for resolved in ops:
            if impl not in select.impls(resolved):
                unregistered.append(f"{rel}:{line} ({resolved}, {impl})")
    assert not unregistered, (
        f"select.accepts asks rules that no import registers: {unregistered}"
    )
