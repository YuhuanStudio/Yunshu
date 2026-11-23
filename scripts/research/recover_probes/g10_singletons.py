from . import Probe

M27 = "/Volumes/P5Plus/models/Jundot/Qwen3.8-27B-oQ4e-mtp"
FN = "/Volumes/Micron/models/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp"

# Skipped: D1112-23 (the row names no quantity), D1112-24 (encode time is a CPU tokenizer timing), D1112-27 (fair
# comparison is the fullcmp harness's own gate, not a probe), conc 128 (os_workgroup is absent from python/: needs code first).
PROBES = [
    Probe(
        key="sampled-vs-greedy-spec",
        rows=("D1112-08",),
        minutes=20,
        mem_gb=45,
        argv=(
            "python",
            "scripts/research/sampledspec_speed.py",
            "--base-src",
            "python",
            "--cand-src",
            "python",
            "--ctx",
            "8192",
            "--kind",
            "code",
            "prose",
            "--reps",
            "1",
            "--tokens",
            "256",
            "--out",
            "/Volumes/Micron/tmp/recover-sampledspec.jsonl",
        ),
        engage=(
            r'"sampling": "greedy"',
            r'"sampling": "sampled"',
            r'"sampling": "qwen"',
            r'"engaged": "fast-keyed"',
            r'"complete": true',
        ),
        note="same tree on both arms: dec_tps of greedy vs sampled vs qwen cells gives the sampling share of the decode step. Delete the out file before a rerun (appends)",
    ),
    Probe(
        key="fn-nospec-decode",
        rows=("D1112-10",),
        minutes=20,
        mem_gb=70,
        argv=(
            "python",
            "scripts/research/recover_ab_receipt.py",
            "--model",
            FN,
            "--out-dir",
            "/Volumes/Micron/tmp/recover-fn-nospec",
            "--single",
            "--ctx",
            "1024",
            "8192",
            "--on-env",
            "YUNSHU_DRAFT=off",
        ),
        engage=(r"RECOVER_AB_RECEIPT ", r'"identical": true', r'"dec_tps": [0-9.]+'),
        note="Flash-Next with drafting off: the no-spec decode tok/s per ctx (tfbench fails closed when the requested mode did not engage)",
    ),
]
