#!/usr/bin/env python3
"""Start one engine server, run the capability matrix against it, kill the server (kill -9 on exit).

Runs INSIDE a gpuq job:  gpuq submit --label capmatrix-27b -- python scripts/research/capmatrix_serve.py \
    --engine yunshu --model /path --out DIR
Engines other than `yunshu` use the snapshot registry (bench_engines.build_launch, the 27B checkpoint).
Exits nonzero if the server never comes up or the verdict is not all_pass (fail closed).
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
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dev"))
import capmatrix  # noqa: E402


def ready(url: str, proc, limit: float) -> str:
    t0 = time.time()
    last = "no answer yet"
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=3) as r:
                return json.load(r)["data"][0]["id"]
        except urllib.error.HTTPError as e:
            # A refused request is an answering server: say what it refused, so a
            # policy (401/403) does not read as a load that never finished.
            last = f"HTTP {e.code}"
            if e.code in (401, 403):
                raise RuntimeError(
                    f"server answers but refuses /v1/models ({last}); the harness's own "
                    "server needs YUNSHU_AUTH_DISABLED"
                ) from e
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2)
    raise RuntimeError(f"server not ready in {limit:.0f}s: last probe: {last}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument(
        "--model",
        help="checkpoint path (yunshu only; others use the snapshot registry)",
    )
    ap.add_argument("--port", type=int, default=18991)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--features", default="vision,thinking")
    ap.add_argument("--ready-s", type=float, default=900)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    home = a.out / f"home-{a.engine}"
    home.mkdir(parents=True, exist_ok=True)
    log = a.out / f"server-{a.engine}.log"
    env = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    if a.engine == "yunshu":
        binp = os.environ.get(
            "TFB_YUNSHU_BIN",
            str(Path(host.MAIN_CHECKOUT) / ".venv/bin/yunshu"),
        )
        # Loopback only: the config on this Mac binds 0.0.0.0, and the CLI refuses an
        # open bind with auth off. A benchmark server has no reason to be reachable.
        cmd = [
            binp,
            "serve",
            "-m",
            a.model,
            "--port",
            str(a.port),
            "--host",
            "127.0.0.1",
        ]
        env.update(
            HF_HUB_OFFLINE="1",
            NO_PROXY="127.0.0.1",
            PYTHONPATH=str(HERE.parents[1] / "python"),
            # A folder of its own: on the user's the server read their keys and settings and
            # connected to the MCP servers they had signed in to.
            HOME=str(home),
            HF_HOME=os.environ.get("HF_HOME")
            or str(Path.home() / ".cache" / "huggingface"),
            # the harness's own loopback server for one measurement needs no key
            YUNSHU_AUTH_DISABLED="1",
            # The prompt cache's SSD tier outlives the server, and the matrix sends the same
            # deterministic documents every run. On the shared tier a run's first long prompt
            # restored the previous run's checkpoint (2048 tokens on the first turn of the
            # cache row, which asserts a cold start) and every long-prompt row began warm.
            # One tier per run: cold at start, disposable with the results directory.
            YUNSHU_APC_DISK_DIR=str(a.out / "apc"),
        )
    else:
        import bench_engines as be

        la = be.build_launch(a.engine, a.port, home, os.environ)
        for link, target in la.links.items():
            Path(link).parent.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(FileExistsError):
                os.symlink(target, link)
        for path, text in la.files.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text)
        cmd, env = la.cmd, la.env
    url = f"http://127.0.0.1:{a.port}"
    with open(log, "wb") as lf:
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
        v = capmatrix.run(
            capmatrix.load_matrix(),
            url,
            model,
            a.engine,
            set(filter(None, a.features.split(","))),
        )
        v["tag"] = a.out.name
        (a.out / f"verdict-{a.engine}.json").write_text(
            json.dumps(v, indent=2, ensure_ascii=False) + "\n"
        )
        for i, r in v["rows"].items():
            print(
                f"{r['status']:5} {i}"
                + ("" if r["status"] in ("pass", "na") else f"  {r['detail']}"),
                flush=True,
            )
        print(f"counts={v['counts']} complete={v['complete']}", flush=True)
        return 0 if v["complete"] else 1
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    sys.exit(main())
