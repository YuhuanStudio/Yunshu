#!/usr/bin/env python3
"""One engine, one checkpoint, three prompt sizes: serve it, measure it, kill it (SPEC-179 step 3).

Runs INSIDE a gpuq job — a timing job, so it takes NO ``--serving-ok`` and waits for an idle
window::

    gpuq submit --label s179-speed-m2b --timeout 10 --mem-gb 8 --out DIR -- \\
        .venv/bin/python scripts/research/s179_speed.py --engine yunshu \\
        --model /path/to/MiniCPM5-2B-mlx-4Bit --out DIR

``--engine yunshu`` serves the checkout this script lives in; ``--engine mlx-vlm`` serves the
pinned stock 0.8.0 on the same checkpoint with APC on, the way a user turns prefix caching on
there. Both get their own prompt-cache tier under ``--out`` so neither starts warm from an earlier
run, and an isolated HOME so neither reads this Mac's config.

The three sizes are the benchmark's own prompt builder at 1K / 8K / 32K tokens (its 260-line
document is ~8.4K, so ~32 tokens a line; the real count per size is in the jsonl's usage). Every
case is written to ``speed.jsonl`` by ``bench_engine_matrix`` itself — this script only adds the
summary read back from it, plus, for yunshu, the status page's ``optimizations`` and
``fallbacks``: the blocks that actually ran and the steps down to a slower path, which is what
"which of our blocks bind and which refuse" asks for. Exits nonzero if the server never comes up,
a case is missing or a case did not answer its prompt.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dev"))
from capmatrix_serve import ready  # noqa: E402

# The benchmark's own anchor: --doc-lines 260 is ~8.4K tokens, so ~32 tokens a line.
SIZES = {"1k": 32, "8k": 248, "32k": 992}
# Speed cases only: the capability rows are step 2 (capmatrix) and would double the job time.
PERF_ONLY = [
    "short_cold",
    "short_warm",
    "decode_code",
    "doc_cold",
    "doc_repeat",
    "doc_edited_tail",
]


def launch(
    engine: str, model: str, port: int, home: Path, out: Path
) -> tuple[list, dict]:
    env = _hermetic.scrub(pythonpath=False)[0]
    env.update(HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1", HOME=str(home))
    if engine == "yunshu":
        binp = os.environ.get(
            "TFB_YUNSHU_BIN", str(Path(host.MAIN_CHECKOUT) / ".venv/bin/yunshu")
        )
        # Loopback only: the config on this Mac binds 0.0.0.0 and the CLI refuses an open bind
        # with auth off. A benchmark server has no reason to be reachable.
        cmd = [binp, "serve", "-m", model, "--port", str(port), "--host", "127.0.0.1"]
        env.update(
            PYTHONPATH=str(HERE.parents[1] / "python"),
            # The gateway inherits ~/.yunshu/keys.json; stored keys make it demand a Bearer key
            # on every route, and the matrix would meet 401 everywhere.
            YUNSHU_AUTH_DISABLED="1",
            # The APC SSD tier outlives the server and these documents are the same every run:
            # on a shared tier the first long prompt restores the previous run's checkpoint and
            # a "cold" cell measures a hit. One tier per run, disposable with the results.
            YUNSHU_APC_DISK_DIR=str(out / "apc"),
        )
        return cmd, env
    import bench_engines as be

    # Stock, no drafter: these checkpoints have none and step 4 measures drafters on its own.
    # APC on — off by default upstream, and then a warm cell measures nothing.
    cmd = [
        be.MLXVLM_PY_080,
        "-m",
        "mlx_vlm.server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    env.update(APC_ENABLED="1")
    return cmd, env


def _case(r: dict, size: str) -> dict:
    """One measured row, as the summary table wants it."""
    usage = r.get("usage") or {}
    return {
        "engine": size,
        "case": r.get("case"),
        "ok": r.get("ok"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "first_content_s": r.get("first_content_s"),
        "decode_tps": r.get("decode_tps"),
        "cached_tokens": r.get("cached_tokens"),
        "error": r.get("error") or r.get("error_body"),
    }


def status_view(url: str) -> dict:
    """The status page's own answers about this server: which blocks ran, which stepped down."""
    # The router is mounted under /v1 like every other route.
    with urllib.request.urlopen(
        urllib.request.Request(url + "/v1/yunshu/status"), timeout=10
    ) as r:
        s = json.load(r)
    return {
        "optimizations": s.get("optimizations"),
        "fallbacks": s.get("fallbacks"),
        "drafter_alarms": s.get("drafter_alarms"),
        "models": [
            {k: m.get(k) for k in ("id", "kind", "loaded", "size_gb")}
            for m in s.get("models") or []
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["yunshu", "mlx-vlm"])
    ap.add_argument("--model", required=True, help="checkpoint path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18992)
    ap.add_argument("--sizes", default="1k,8k,32k")
    ap.add_argument("--ready-s", type=float, default=900)
    # Both engines get the same explicit "no thinking" request. The engine stays neutral here: our documented rule
    # is the template's own default (yunshu_gateway/sampling_defaults.request_mode), as vLLM does, so a model whose
    # template opens a think block thinks unless asked not to — and MiniCPM-V-4.7's template does. Stock mlx-vlm
    # fills enable_thinking=False into the template kwargs itself (prompt_utils.py), so without an explicit flag the
    # two arms would render different prompts and the 4.7 cell would spend its budget on reasoning. Both spellings
    # are accepted by both servers (stock's chat schema carries enable_thinking and allows extras).
    ap.add_argument(
        "--no-think", default="both", choices=["kwargs", "flag", "both", "none"]
    )
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    home = a.out / f"home-{a.engine}"
    home.mkdir(parents=True, exist_ok=True)
    jsonl = a.out / "speed.jsonl"
    cmd, env = launch(a.engine, a.model, a.port, home, a.out)
    url = f"http://127.0.0.1:{a.port}"
    model = "?"
    with open(a.out / f"server-{a.engine}.log", "wb") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=_hermetic.server_env(declared=env),
            start_new_session=True,
        )
    try:
        model = ready(url, proc, a.ready_s)
        print(f"engine={a.engine} model={model} ready", flush=True)
        for size in a.sizes.split(","):
            size = size.strip()
            lines = SIZES[size]
            print(f"--- {size} ({lines} lines) ---", flush=True)
            bench = [
                sys.executable,
                str(HERE / "bench_engine_matrix.py"),
                "--url",
                url,
                "--model",
                model,
                "--engine",
                f"{a.engine}-{size}",
                "--checkpoint",
                a.model,
                "--pid",
                str(proc.pid),
                "--output",
                str(jsonl),
                "--doc-lines",
                str(lines),
                "--no-think",
                a.no_think,
                "--only",
                *PERF_ONLY,
                "--note",
                f"s179 step3 {size} ({lines} lines)",
            ]
            with contextlib.suppress(subprocess.CalledProcessError):
                subprocess.run(
                    bench, check=True, env=_hermetic.scrub(pythonpath=False)[0]
                )
        if a.engine == "yunshu":
            try:
                (a.out / "status-yunshu.json").write_text(
                    json.dumps(status_view(url), indent=2, ensure_ascii=False) + "\n"
                )
            except Exception as e:  # noqa: BLE001
                print(f"status view failed: {e!r}", flush=True)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)

    rows = [json.loads(x) for x in jsonl.read_text().splitlines() if x.strip()]
    # A perf row carries no engine of its own: the meta row above it names the size it belongs to.
    cases = []
    for r in rows:
        if r.get("kind") == "meta":
            size = str(r.get("engine") or "")
        elif r.get("kind") == "perf":
            cases.append(_case(r, size))
    summary = {
        "engine": a.engine,
        "checkpoint": a.model,
        "model": model,
        "sizes": [s.strip() for s in a.sizes.split(",")],
        "cases": cases,
    }
    (a.out / f"summary-{a.engine}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    for c in summary["cases"]:
        print(
            f"{c['engine']!s:16} {c['case']!s:16} ok={c['ok']!s:5} prompt={c['prompt_tokens']} "
            f"first={c['first_content_s']} tps={c['decode_tps']} cached={c['cached_tokens']}"
            + (f"  {c['error']}" if c["error"] else ""),
            flush=True,
        )
    want = len(summary["sizes"]) * len(PERF_ONLY)
    bad = [c for c in summary["cases"] if not c["ok"]]
    print(f"cases={len(summary['cases'])}/{want} not_ok={len(bad)}", flush=True)
    return 0 if len(summary["cases"]) == want and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
