"""Group 1: concurrent / mixed-cell A/B (docs/research/recover/PROBES.md, NEEDS-GPU grouping 1).

Server probes run recover_serve_run.py (isolated HOME on the external disk) around one client. Module constants with
no setting (IDLE_BUDGET, SHORT_*, SLOPE_PRIOR) are overridden through YUNSHU_RECOVER_CONSTS + the sitecustomize
directory; the wrapper fails the run when an override was not applied in the server. Interleaving of arms and the 3 reps
come from submitting the arm probes alternately (each probe is one rep).
"""

import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

M27 = f"{host.MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp"
FN = f"{host.MODELS_SECONDARY}/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp"
SITE = str(Path(__file__).resolve().parents[1] / "recover_consts_site")
DRV = "yunshu_engine.round_driver.driver"
ALLOC = "yunshu_engine.round_driver.allocate"
SERVED = (
    r"RECOVER_SERVE \{\"client_rc\": 0, \"server_alive\": true, "
    r"\"overrides_missing\": \[\]"
)


def serve(model, key, client):
    return (
        "python",
        "scripts/research/recover_serve_run.py",
        "--model",
        model,
        "--tag",
        key,
        "--",
        *client,
    )


def consts_engage(consts):
    return r"\"consts\": \"" + consts.replace(".", r"\.") + r"\""


def mixed(key, rows, consts="", note=""):
    """One 128K prompt with 7 x 1K prompts arriving 20 s later (8 concurrent)."""
    engage = [
        SERVED,
        r"RECOVER_MIXED \{\"long_ttft_s\": [0-9.]+, \"shorts\": 7, "
        r"\"short_ttft_p50_s\": [0-9.]+",
    ]
    env = {}
    if consts:
        env = {"PYTHONPATH": SITE, "YUNSHU_RECOVER_CONSTS": consts}
        engage.append(consts_engage(consts))
    return Probe(
        key=key,
        rows=rows,
        minutes=20,
        mem_gb=60,
        argv=serve(
            M27,
            key,
            (
                "scripts/research/recover_mixed_ttft.py",
                "--url",
                "{url}",
                "--model",
                "{model}",
                "--out",
                "{out}",
                "--long-tokens",
                "131072",
                "--short-tokens",
                "1024",
                "--shorts",
                "7",
                "--delay",
                "20",
            ),
        ),
        engage=tuple(engage),
        env=env,
        note=note or "1K prompts beside a 128K prefill: short p50/p95 TTFT, long TTFT",
    )


def burst(
    key,
    rows,
    model=M27,
    only="solo,burst4,burst8",
    ctx=1024,
    tokens=600,
    env=None,
    consts="",
    mem=45,
):
    engage = [SERVED, r"complete: true"] + [rf"(?m)^{s} \[" for s in only.split(",")]
    env = dict(env or {})
    if consts:
        env.update(PYTHONPATH=SITE, YUNSHU_RECOVER_CONSTS=consts)
        engage.append(consts_engage(consts))
    return Probe(
        key=key,
        rows=rows,
        minutes=20,
        mem_gb=mem,
        argv=serve(
            model,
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
                str(tokens),
                "--ctx-tokens",
                str(ctx),
                "--only",
                only,
            ),
        ),
        engage=tuple(engage),
        env=env,
    )


PROBES = [
    # conc 15: IDLE_BUDGET 2048 (default; also the base arm of row 16) vs 4096
    mixed("conc-mixed-base", ("conc-15", "conc-16"), note="base arm of rows 15, 16"),
    mixed("conc-mixed-idle4096", ("conc-15",), f"{DRV}.IDLE_BUDGET=4096"),
    # conc 16: SHORT_* sweep, one constant per arm
    mixed("conc-mixed-short-first-1024", ("conc-16",), f"{DRV}.SHORT_FIRST=1024"),
    mixed("conc-mixed-jump-ratio-6", ("conc-16",), f"{DRV}.SHORT_JUMP_RATIO=6"),
    mixed("conc-mixed-jump-max-4096", ("conc-16",), f"{DRV}.SHORT_JUMP_MAX=4096"),
    mixed("conc-mixed-streak-4", ("conc-16",), f"{DRV}.SHORT_STREAK_MAX=4"),
    mixed("conc-mixed-streak-64", ("conc-16",), f"{DRV}.SHORT_STREAK_MAX=64"),
    # conc 19: per-row decode rate at 1/4/8 rows (burst lines) against SLOPE_PRIOR
    burst("conc-slope-base", ("conc-19",)),
    burst("conc-slope-0", ("conc-19",), consts=f"{ALLOC}.SLOPE_PRIOR=0.0"),
    burst("conc-slope-10", ("conc-19",), consts=f"{ALLOC}.SLOPE_PRIOR=0.1"),
    # conc 21: YUNSHU_QUEUE_LIMIT at 8 concurrent requests (orphan-grace disconnect half: no script, skipped)
    burst("conc-queue-8", ("conc-21",), only="burst8", env={"YUNSHU_QUEUE_LIMIT": "8"}),
    burst(
        "conc-queue-16", ("conc-21",), only="burst8", env={"YUNSHU_QUEUE_LIMIT": "16"}
    ),
    burst(
        "conc-queue-64", ("conc-21",), only="burst8", env={"YUNSHU_QUEUE_LIMIT": "64"}
    ),
    # conc 26: GIL switch interval at 8 concurrent (client-side token_times only; no loop-lag metric is exposed)
    burst(
        "conc-gil-0-5ms",
        ("conc-26",),
        only="burst8",
        env={"YUNSHU_GIL_SWITCH_MS": "0.5"},
    ),
    burst(
        "conc-gil-5ms", ("conc-26",), only="burst8", env={"YUNSHU_GIL_SWITCH_MS": "5"}
    ),
    # conc 59: ragged decode attention, kernel level (B=8 x 40K) and 8-concurrent 40K on the 27B
    Probe(
        key="conc-ragged-kernel-40k",
        rows=("conc-59",),
        minutes=20,
        mem_gb=16,
        argv=(
            "python",
            "scripts/research/bench_ragged_decode_attention.py",
            "--lengths",
            *["40000"] * 8,
            "--ab",
            "--iters",
            "30",
        ),
        engage=(r"\"read_roofline_GB/s\": [0-9.]+", r"\"pct_roof\": [0-9.]+"),
        note="no model: ragged vs upstream view/contig/fallback, interleaved medians",
    ),
    burst(
        "conc-burst8-40k", ("conc-59",), only="burst8", ctx=40000, tokens=300, mem=70
    ),
    # conc 138: Flash-Next lone row beside a joining row
    burst(
        "conc-fn-lone-row",
        ("conc-138",),
        model=FN,
        only="solo,stagger,burst2",
        mem=70,
    ),
]
