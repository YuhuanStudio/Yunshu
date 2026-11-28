import sys
from pathlib import Path

from . import Probe

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python"))
from yunshu_verify import paths as host  # noqa: E402

MODEL = f"{host.MODELS_PRIMARY}/Jundot/Qwen3.8-27B-oQ4e-mtp"
OUT = f"{host.BUILD_ROOT}/recover"
# tfbench prints one JSON line per row: the session row carries the engaged mode read from the server log, and a
# decode row per (ctx, kind) cell; a run that never reached a decode cell, or engaged another mode, fails.
SESSION = r'"part": "session".*"engaged_spec_mode": "%s"'
DECODE_1K = r'"part": "decode", "ctx": 1024, "kind": "(code|prose)"'
DECODE_32K = r'"part": "decode", "ctx": 32768, "kind": "(code|prose)"'


def tfbench(key: str, env: list[str], ctxs=(1024, 32768)) -> tuple[str, ...]:
    argv = [
        "python",
        "scripts/research/tfbench.py",
        "--engine",
        "yunshu",
        "--part",
        "decode",
        "--model",
        MODEL,
        "--out",
        f"{OUT}/{key}.jsonl",
        "--phases",
        "cold",
        "--long-ask",
        "--allow-eos",
        "--decode-tokens",
        "256",
        "--only-kind",
        "code",
        "--only-kind",
        "prose",
    ]
    for c in ctxs:
        argv += ["--only-ctx", str(c)]
    for e in env:
        argv += ["--env", e]
    return tuple(argv)


def mtp_block(n: int) -> Probe:
    return Probe(
        key=f"spec-mtp-block{n}",
        rows=("spec-4",),
        minutes=20,
        mem_gb=45,
        argv=tfbench(
            f"spec-mtp-block{n}", ["YUNSHU_DRAFT=mtp", f"YUNSHU_MTP_BLOCK_SIZE={n}"]
        ),
        engage=(SESSION % "mtp", DECODE_1K, DECODE_32K),
        note=f"K-MTPBLK: MTP block {n} on 27B oQ4e, code+prose x 1K/32K, cold greedy 256 tokens; "
        "json cells are not run (json-schema with speculation is unsupported). Compare decode tok/s across the four probes",
    )


def tree(mode: str, rows: tuple[str, ...]) -> Probe:
    return Probe(
        key=f"spec-tree-{mode}",
        rows=rows,
        minutes=20,
        mem_gb=45,
        argv=tfbench(
            f"spec-tree-{mode}",
            [f"YUNSHU_SPEC_TREE={mode}"],
            ctxs=(1024, 32768),
        ),
        engage=(SESSION % "dflash", DECODE_1K, DECODE_32K),
        note=f"DFlash drafter, YUNSHU_SPEC_TREE={mode}: first 32K cold request TTFT and decode with/without the load-time "
        "fast-tree kernel pre-compile (compare ready_s and the first cell's ttft across auto/off)",
    )


PROBES = [
    *[mtp_block(n) for n in (3, 4, 6, 8)],
    tree("auto", ("spec-24", "spec-137")),
    tree("off", ("spec-24", "spec-137")),
    Probe(
        key="spec-dflash-linear8",
        rows=("spec-211",),
        minutes=20,
        mem_gb=45,
        argv=tfbench("spec-dflash-linear8", ["YUNSHU_MTP_BLOCK_SIZE=8"]),
        engage=(SESSION % "dflash", DECODE_1K, DECODE_32K),
        note="DFlash with the block ceiling 8 against the default tree run (spec-tree-auto): linear-8 vs tree pilot",
    ),
]
