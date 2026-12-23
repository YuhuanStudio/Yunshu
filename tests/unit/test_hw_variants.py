"""HWV guard (docs/research/modv2/HW_VARIANTS.md): the variant table is complete and consistent with the device gates, the APC arithmetic key keeps its bytes,
and nothing outside the probe reads the GPU's identity to decide what to run (CPU, synthetic devices)."""

import ast
import itertools
import re
from pathlib import Path

import pytest

from yunshu_engine.kernels import gpu_probe, variants
from yunshu_engine.kernels.variants import OPS, Fallback, Variant

PY = Path(__file__).resolve().parents[2] / "python"


def caps(arch, os="26.2", lib=True, name=None, mlx="0.32.4"):
    gen = gpu_probe.parse_architecture(arch)[0]
    name = name or ("Apple M5 Max" if gen and gen >= 17 else "Apple M3 Max")
    return gpu_probe.build_caps(
        {"architecture": arch, "device_name": name},
        os_version=os,
        mlx_version=mlx,
        metallib_nax=lib,
    )


ARCHS = [
    "applegpu_g13g",
    "applegpu_g14s",
    "applegpu_g15s",
    "applegpu_g16s",
    "applegpu_g17s",
    "applegpu_g17p",
    "applegpu_g18p",
    "applegpu_g19s",
]
GRID = [
    caps(a, o, l)
    for a, o, l in itertools.product(ARCHS, ["15.1", "26.1", "26.2"], [True, False])
] + [
    caps("air64_v26", name="Apple Paravirtual device"),
    caps("applegpu_g17s", mlx="0.32.2"),
]


def _qualnames(rel: str) -> set[str]:
    names: set[str] = set()

    def walk(node, prefix=""):
        for c in ast.iter_child_nodes(node):
            if isinstance(c, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(prefix + c.name)
                walk(c, prefix + c.name + ".")
            else:
                walk(c, prefix)

    walk(ast.parse((PY / rel).read_text()))
    return names


# 1. the table ---------------------------------------------------------------------------------------------------------------
def test_every_op_has_both_sides_and_a_fallback_states_its_cost():
    assert len(OPS) >= 9
    for name, op in OPS.items():
        assert isinstance(op.nax, Variant) and op.contract.strip(), name
        assert isinstance(op.simd, Variant | Fallback), name
        if isinstance(op.simd, Fallback):
            assert op.simd.reason.strip() and op.simd.cost.strip() and op.simd.exact, (
                f"{name}: a fallback must be exact and carry its cost"
            )


def test_every_implementation_symbol_exists():
    for name, op in OPS.items():
        for v in (op.nax, op.simd):
            if isinstance(v, Variant) and v.impl:
                rel, _, qual = v.impl.partition("::")
                assert (PY / rel).is_file() and qual in _qualnames(rel), (
                    f"{name}: {v.impl}"
                )


def test_every_physical_device_gets_a_variant_for_every_op():
    for c in GRID:
        plan = variants.select(c)
        for op, chosen in plan.chosen.items():
            if not c.paravirtual:
                assert chosen != "none", (op, c.fingerprint())
    assert set(variants.select(GRID[0]).chosen) == set(OPS)


def test_the_nax_requirement_is_the_modules_gate(monkeypatch):
    from yunshu_engine.kernels import attn_prefill, nax_prefill

    for c in GRID:
        monkeypatch.setattr(gpu_probe, "caps", lambda c=c: c)
        assert (
            variants._nax(c)
            == attn_prefill.supported_device()
            == (nax_prefill.m5_class() and nax_prefill.mlx_supported())
        ), c.fingerprint()


def test_a_module_that_refused_leaves_its_op_on_the_declared_fallback_or_mlx_stock():
    m5 = caps("applegpu_g17s")
    assert variants.select(m5).chosen["linear.prefill"] == "nax-atoms"
    assert (
        variants.select(m5, {"linear.prefill": False}).chosen["linear.prefill"]
        == "fallback"
    )
    assert (
        variants.select(m5, {"attention.prefill": False}).chosen["attention.prefill"]
        == "stock"
    )  # MLX's own NAX attention runs


def test_plans_differ_between_a_nax_and_a_simd_device_and_the_id_names_the_device():
    m5, m3 = (
        variants.select(caps("applegpu_g17s")),
        variants.select(caps("applegpu_g15s")),
    )
    assert (
        m5.chosen["linear.prefill"] != m3.chosen["linear.prefill"]
        and m5.id() != m3.id()
    )
    assert m3.chosen["sdpa.chunk"] == "sdpa-chunk" and m5.chosen["sdpa.chunk"] == "off"
    old_os = variants.select(caps("applegpu_g17s", os="26.1"))
    assert (
        old_os.chosen["linear.prefill"] == "fallback"
        and old_os.chosen["sdpa.chunk"] == "sdpa-chunk"
    )  # an M5 on a macOS without NAX runs the simd side
    assert variants.select(caps("applegpu_g17s")).id() != old_os.id()


# 2. the APC arithmetic key -----------------------------------------------------------------------------------------------
def _old_compose(
    matmul, gdn, single_row, grid, ane
):  # Engine._prefill_kernel_id's return line before the move, verbatim
    return f"{matmul}+{gdn}{single_row}{grid}{ane}"


@pytest.mark.parametrize(
    "parts",
    list(
        itertools.product(
            [
                "stock",
                "lane-qmm",
                "stock-qmm-gt512",
                "stock-qmm-gt512+nax-lane-0123456789abcdef",
                "split64-v1+nax-lane-0123456789abcdef",
            ],
            ["gdn-step", "gdn-chunked-ge64", "gdn-chunked-pad64-v1"],
            ["", "+single-row-invariant-v1"],
            ["", "+apc-grid512-v2", "+split64-v1+attn-bq32-swz-0123456789ab"],
            ["", "+ane-ffn-splash-v1"],
        )
    ),
)
def test_the_arithmetic_key_keeps_its_bytes(parts):
    matmul, gdn, single_row, grid, ane = parts
    assert variants.compose_kernel_id(
        matmul=matmul, gdn=gdn, single_row=single_row, grid=grid, ane=ane
    ) == _old_compose(*parts)


def test_the_m5_split_plan_key_literal():
    key = variants.compose_kernel_id(
        matmul="split64-v1+nax-lane-0123456789abcdef",
        gdn="gdn-chunked-pad64-v1",
        single_row="+single-row-invariant-v1",
        grid="+split64-v1+attn-bq32-swz-0123456789ab",
        ane="",
    )
    assert (
        key
        == "split64-v1+nax-lane-0123456789abcdef+gdn-chunked-pad64-v1+single-row-invariant-v1+split64-v1+attn-bq32-swz-0123456789ab"
    )


def test_the_engine_composes_through_the_function():
    src = (PY / "yunshu_engine/engine.py").read_text()
    assert (
        "variants.compose_kernel_id(" in src
        and 'return f"{matmul}+{arithmetic_id.gdn_id(plan)}' not in src
    )


# 3. no device reads outside the probe -------------------------------------------------------------------------------------
READS = re.compile(
    r'"architecture"|"device_name"|\b_generation\(|\bm5_class\(|\bpre_nax_device\(|\bis_nax_available\(|\bparse_architecture\('
)
# shrink-only: every file below only DEFINES or CALLS a thin wrapper over DeviceCaps (or reads an unrelated "device_name"); a new reader fails the test,
# a removed one must leave this table.
ALLOW = {
    "yunshu_gateway/routers/lmstudio.py": "a field name of LM Studio's model list (the model's architecture)",
    "yunshu_gateway/diagnostics/system.py": "hardware report (device name text)",
    "yunshu_cli/integrations/agent_config.py": "unrelated device_name key",
    "yunshu_engine/apc_storage.py": "storage device name, not the GPU",
    "yunshu_engine/kernels/omlx/__init__.py": "is_nax_available: the wrapper over DeviceCaps.nax",
    "yunshu_engine/kernels/omlx/packed_linear.py": "calls is_nax_available",
    "yunshu_engine/arch/qwen4/kernels/tf_flash_next/base.py": "_generation: caps.generation or 0",
    "yunshu_engine/kernels/attn_prefill.py": "calls nax_prefill.m5_class",
    "yunshu_engine/kernels/gpu_probe.py": "the probe",
    "yunshu_engine/kernels/nax_prefill.py": "m5_class: the wrapper over DeviceCaps.nax",
    "yunshu_engine/kernels/sdpa_chunk.py": "pre_nax_device: the wrapper over DeviceCaps.pre_nax",
    "yunshu_engine/kernels/tensorfold/lane_qmm.py": "_generation: parse_architecture",
    "yunshu_engine/utils/hardware.py": "hardware report (device name text)",
    "yunshu_gateway/model_card_formats.py": "unrelated device_name key",
    "yunshu_gateway/routers/admin_models.py": "unrelated device_name key",
}


def test_nothing_outside_the_probe_reads_the_gpu_identity():
    found = {}
    for p in PY.rglob("*.py"):
        lines = [
            ln
            for ln in p.read_text().splitlines()
            if READS.search(ln) and not ln.lstrip().startswith(("#", '"""'))
        ]
        if lines:
            found[p.relative_to(PY).as_posix()] = lines
    assert set(found) == set(ALLOW), (
        f"new device readers {sorted(set(found) - set(ALLOW))}: read gpu_probe.caps() instead; "
        f"allowlist entries that no longer read {sorted(set(ALLOW) - set(found))}: delete them"
    )


def test_sg8_fallback_is_declared_and_counted_when_lane_is_not_ready():
    import ast
    from pathlib import Path

    from yunshu_engine.kernels import variants

    assert "linear_rows_sg8" in variants.OPS["linear.rows"].contract
    src = Path(variants.__file__).parents[1].joinpath("serving_kernels.py").read_text()
    tree = ast.parse(src)
    hits = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.UnaryOp)
        and isinstance(n.test.op, ast.Not)
        and ast.unparse(n.test.operand) == "ready()"
        and "linear_rows_sg8" in ast.unparse(n)
    ]
    assert hits, (
        "serving_kernels must record linear_rows_sg8 when lane_qmm is not ready"
    )
