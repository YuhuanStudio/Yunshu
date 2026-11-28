import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

F27 = f"{host.MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp"
FN = f"{host.MODELS_SECONDARY}/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp"
OUT = f"{host.BUILD_ROOT}/recover"

PROBES = [
    Probe(
        key="kern-qmv-rows-27b",
        rows=("prefillk-56",),
        minutes=20,
        mem_gb=10,
        argv=("python", "scripts/research/dense_m_probe.py", "--model", F27, "--quant"),
        engage=(r"dense_m_probe done: \d+ shapes, 0 without a floor", r"floor=\d+"),
        note="per-row identity of MLX quantized_matmul (qmv thin-N: in_proj_a/b, router) at M=1..2048 vs the full chunk on the 27B's real quantized shapes, on M5",
    ),
    Probe(
        key="kern-lane-small-m",
        rows=("prefillk-226",),
        minutes=20,
        mem_gb=10,
        argv=(
            "python",
            "scripts/research/lane_small_m_sweep.py",
            "--output",
            f"{OUT}/kern-lane-small-m.jsonl",
            "--rows",
            "1",
            "2",
            "4",
            "8",
        ),
        engage=(r"mlp\.gate_up 1 \{", r"gdn\.out5 2 \{", r"complete: true"),
        note="lane kernel vs quantized_matmul GB/s at M=1,2 (rolled-tile fallback) on the 27B projection shapes; same_bits_as_default in the jsonl. The script has no 8-bit shapes (prefillk-172 not covered)",
    ),
    Probe(
        key="kern-nax-gather",
        rows=("prefillk-429", "vendordocs-vendored-7"),
        minutes=20,
        mem_gb=10,
        argv=("python", "scripts/research/nax_gather_check.py"),
        engage=(
            r"(?m)E=512 N=\d+ K=\d+ b=2 .* ok$",
            r"(?m)E=512 N=\d+ K=\d+ b=3 .* ok$",
        ),
        note="NAX expert gather vs stock gather_qmm on the Flash-Next bank shapes (2/3-bit): error, m-independence, TFLOP/s (stands in for w1_moe_nax)",
    ),
    Probe(
        key="kern-nax-census",
        rows=("prefillk-429", "vendordocs-vendored-7"),
        minutes=20,
        mem_gb=4,
        argv=(
            "python",
            "scripts/research/nax_census.py",
            "--out",
            f"{OUT}/kern-nax-census.json",
            f"q27={F27}",
            f"fn={FN}",
        ),
        engage=(r"q27: \d+ weight modules", r"fn: \d+ weight modules"),
        note="NAX coverage census of both checkpoints with the M5 predicates (stands in for w3_nax_map); device block in the json says whether NAX is enabled",
    ),
    Probe(
        key="kern-moe-gather-rows",
        rows=("gemmamoeane-47", "gemmamoeane-96"),
        minutes=20,
        mem_gb=10,
        argv=("python", "scripts/research/moe_gather_rows_probe.py", "--rows", "16"),
        engage=(
            r"moe_gather_rows_probe done: 0 differing cells",
            r"top-k=8 rows=16: equal",
        ),
        note="only the gather row-invariance half of 47; the M=1 top-8 kernel and the chunked-SDPA M5 A/B (96, already queued) are NOT answered",
    ),
    Probe(
        key="kern-ragged-decode",
        rows=("fn-349",),
        minutes=20,
        mem_gb=10,
        argv=(
            "python",
            "scripts/research/bench_ragged_decode_attention.py",
            "--lengths",
            "131000",
            "500",
            "500",
            "500",
            "500",
            "500",
            "500",
            "500",
            "--ab",
        ),
        engage=(r'"ragged": \{', r'"max_abs_err": [0-9.e-]+'),
        note="ragged decode attention at 128K beside 7 short rows vs stock dense: max_abs_err per path. Not the bit-identity script lead/probe p349 (absent here)",
    ),
    Probe(
        key="kern-fn-gdn-identity",
        rows=("fn-349",),
        minutes=20,
        mem_gb=70,
        argv=(
            "python",
            "scripts/research/flashnext80_gdn_identity.py",
            "--model",
            FN,
            "--out",
            f"{OUT}/kern-fn-gdn-identity.jsonl",
        ),
        engage=(r'"kind": "identity"', r'"complete": true'),
        note="Flash-Next GDN plan window rows vs serial rows on a real layer (companion identity check)",
    ),
]
