"""Group 2: prefill A/B at 8K / 32K / 128K (docs/research/recover/PROBES.md, NEEDS-GPU grouping 2).

Arms are separate probes (one rep each; submit them alternately for interleaving). Constants without a setting
(CHUNK, LONG_CHUNK) go through YUNSHU_RECOVER_CONSTS + the sitecustomize directory (see g01_conc.py).
"""

import sys
from pathlib import Path

from . import Probe
from .g01_conc import ALLOC, DRV, FN, M27, SERVED, SITE, consts_engage, serve  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = f"{host.BUILD_ROOT}/recover/out"


def chunk_probe(key, rows, consts):
    """One MTP decode row beside an 8K prompt: the row's decode rate while the prompt prefills, CHUNK as an arm."""
    return Probe(
        key=key,
        rows=rows,
        minutes=20,
        mem_gb=50,
        argv=serve(
            M27,
            key,
            (
                "scripts/research/bench_mixed_load.py",
                "--url",
                "{url}",
                "--model",
                "{model}",
                "--tokenizer",
                M27,
                "--streams",
                "1",
                "--pp",
                "8192",
                "--gen",
                "800",
                "--warm-s",
                "8",
                "--label",
                key,
                "--output",
                "{out}",
            ),
        ),
        engage=(
            SERVED,
            r"\"long_ttft_s\": [0-9.]+, \"bg_rate_before\": \[[0-9.]+\], "
            r"\"bg_rate_during_prefill\": \[[0-9.]+\]",
            consts_engage(consts),
        ),
        env={"PYTHONPATH": SITE, "YUNSHU_RECOVER_CONSTS": consts},
    )


def long_chunk_probe(key, consts):
    """Cold 32K prefill (solo TTFT) with LONG_CHUNK as the arm; atoms apply from position 16384."""
    return Probe(
        key=key,
        rows=("prefillk-14",),
        minutes=20,
        mem_gb=55,
        argv=serve(
            M27,
            key,
            (
                "scripts/research/conc_probe.py",
                "--url",
                "{url}",
                "--model",
                "{model}",
                "--out",
                "{out}",
                "--tokens",
                "16",
                "--ctx-tokens",
                "32768",
                "--only",
                "solo",
            ),
        ),
        engage=(
            SERVED,
            r"complete: true",
            r"(?m)^solo \[\('A', ",
            consts_engage(consts),
        ),
        env={"PYTHONPATH": SITE, "YUNSHU_RECOVER_CONSTS": consts},
        note="cancel latency half of row 14 has no script; constant PREFILL_STEP is not read by the driver here",
    )


def attn_probe(key, mode, ntok):
    """Yunshu-engine plain prefill (cold, 2048-row chunks), YUNSHU_PREFILL_ATTENTION tile vs stock."""
    return Probe(
        key=key,
        rows=("prefillk-58",),
        minutes=20,
        mem_gb=60,
        argv=(
            "python",
            "scripts/research/prefill_profile.py",
            "--engine",
            "yunshu",
            "--ntok",
            str(ntok),
            "--chunk",
            "2048",
            "--mode",
            "plain",
            "--reps",
            "3",
        ),
        engage=(
            r"\"mode\": \"plain\"",
            rf"\"ntok\": {ntok}",
            r"\"engine\": \"yunshu\"",
            r"\"wall_s\": [0-9.]+",
        ),
        env={"YUNSHU_PREFILL_ATTENTION": mode},
        note="tile = BQ32 NAX attention (default); stock = split-invariant mode off",
    )


def nax_probe(key, rows, arms, tokens=("8192", "32768")):
    out = f"{OUT}/{key}.jsonl"
    return Probe(
        key=key,
        rows=rows,
        minutes=20,
        mem_gb=60,
        argv=(
            "bash",
            "scripts/research/recover_fresh.sh",
            out,
            "python",
            "scripts/research/nax_prefill_probe.py",
            "--mode",
            "model",
            "--model",
            M27,
            "--out",
            out,
            "--tokens",
            *tokens,
            "--chunks",
            "2048",
            "--reps",
            "2",
            "--arms",
            *arms,
        ),
        engage=(
            r"\"type\": \"engagement\"",
            *[
                rf"\"arm\": \"{a}\""
                for a in arms
                if a not in ("base", "planes", "stock")
            ],
            r"\"cache_bit_equal\": true",
            r"\"type\": \"complete\", \"success\": true",
        ),
        note="dispatch arms refuse to run when the candidate did not engage; cache_bit_equal is the identity check",
    )


def fn_probe(key, rows, ctx, env=(), profiled=False):
    out = f"{OUT}/{key}.json"
    argv = [
        "bash",
        "scripts/research/recover_fresh.sh",
        out,
        "python",
        "scripts/research/fnprefill_profile.py",
        "--model",
        FN,
        "--ctx",
        *[str(c) for c in ctx],
        "--out",
        out,
    ]
    if not profiled:
        argv.append("--plain")
    for kv in env:
        argv += ["--env", kv]
    return Probe(
        key=key,
        rows=rows,
        minutes=20,
        mem_gb=70,
        argv=tuple(argv),
        engage=(r"\"ttft_s\": [0-9.]+", r"\"chunk_wall_s\": \[[0-9.]+"),
        env={
            "TFB_WORK": f"{host.BUILD_ROOT}/tfnew",
            "TFB_YUNSHU_SRC": str(REPO / "python"),
            "TFB_OUT": f"{OUT}/tfb-{key}",
            "TFB_PORT_LAST": "18996",
        },
        note="Flash-Next cold prefill on the real server path, one server for all contexts",
    )


PROBES = [
    # prefillk 13: CHUNK 128 vs 512 (default) with one MTP row beside an 8K prompt
    chunk_probe("prefill-chunk-512", ("prefillk-13",), f"{DRV}.CHUNK=512"),
    chunk_probe("prefill-chunk-128", ("prefillk-13",), f"{DRV}.CHUNK=128"),
    # prefillk 14: LONG_CHUNK 1024 / 2048 (default) / 4096 at 32K
    long_chunk_probe("prefill-long-1024", f"{DRV}.LONG_CHUNK=1024"),
    long_chunk_probe("prefill-long-2048", f"{DRV}.LONG_CHUNK=2048"),
    long_chunk_probe("prefill-long-4096", f"{DRV}.LONG_CHUNK=4096"),
    # prefillk 58: tile vs stock attention at 8K / 32K
    attn_probe("prefill-attn-tile-8k", "tile", 8192),
    attn_probe("prefill-attn-stock-8k", "stock", 8192),
    attn_probe("prefill-attn-tile-32k", "tile", 32768),
    attn_probe("prefill-attn-stock-32k", "stock", 32768),
    # prefillk 145 / 114: the 128-row NAX tile against the stock path at 8K / 32K (cache identity checked)
    nax_probe(
        "prefill-nax-tile128", ("prefillk-145", "prefillk-114"), ("base", "tile128")
    ),
    # prefillk 165: lane 64 / 128 row arms (identity + speed against base)
    nax_probe("prefill-nax-lane", ("prefillk-165",), ("base", "lane64", "lane128")),
    # prefillk 139: narrow-output projection arms
    nax_probe("prefill-nax-narrow", ("prefillk-139",), ("base", "narrow", "combo")),
    # prefillk 341 / 136: BQ 64 vs 128 attention tile, bit-equality against stock SDPA at 64K / 128K keys (no model)
    Probe(
        key="prefill-attn-bq-64k",
        rows=("prefillk-341", "prefillk-136"),
        minutes=20,
        mem_gb=16,
        argv=(
            "bash",
            "scripts/research/recover_fresh.sh",
            f"{OUT}/prefill-attn-bq-64k.jsonl",
            "python",
            "scripts/research/prefillspeed_attn.py",
            "--out",
            f"{OUT}/prefill-attn-bq-64k.jsonl",
            "--keys",
            "8192",
            "32768",
            "65536",
            "131072",
            "--bq",
            "64",
            "128",
        ),
        engage=(
            r"\"type\": \"engagement\"",
            r"\"type\": \"attn\", \"keys\": 65536, \"arm\": \"bq128\", \"equal\": true",
            r"\"type\": \"attn\", \"keys\": 131072, \"arm\": \"bq64\", \"equal\": true",
        ),
        note="row 136 (bf16 prompt tile) is mapped here as the nearest existing tile A/B; see the wrapped script's mismatch exit",
    ),
    # fn 25: QSA sparse prefill on vs off at 8K / 32K / 128K
    fn_probe(
        "prefill-fn-qsa1",
        ("fn-25",),
        (8192, 32768, 131072),
        ("YUNSHU_QSA_SPARSE_PREFILL=1",),
    ),
    fn_probe(
        "prefill-fn-qsa0",
        ("fn-25",),
        (8192, 32768, 131072),
        ("YUNSHU_QSA_SPARSE_PREFILL=0",),
    ),
    # fn 1: where Flash-Next prefill time goes (class spans) at 8K; the base wall comes from prefill-fn-qsa1
    fn_probe("prefill-fn-profiled-8k", ("fn-1",), (8192,), profiled=True),
]
