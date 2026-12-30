"""Owner-accounting memory probe: one long prompt on one engine tree, the memory ledger read at every stage.

Why: a paired memory cell (generic layer vs dense layer, Gemma-4 e4b at 32K) showed +1.04 GiB of process footprint while the Metal peak differed by
0.15 GiB and the idle owner ledger was equal. This reads, from ``/v1/yunshu/memory``, the ledger (owners, active, cache), the Metal peak and the
process footprint at: after load, after the long request, and after idle (30 s, then a second idle read), so the retained part (allocator cache,
unowned) is separated from the resident part (live KV, APC). One tree per run; run it once per arm and compare with ``--compare A.json B.json``.

    gpuq submit --label g4mem-generic --priority 6 --mem-gb 30 -- python scripts/research/long_memory_probe.py MODEL --tree TREE --out A.json
    python scripts/research/long_memory_probe.py --compare A.json B.json

Fails closed: an incomplete stream, a prompt more than 5% off the target, or a missing memory field is an error (exit 1).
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
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

GIB = 2**30
TARGET_TOKENS = 32768
DECODE = 64
TOLERANCE = 0.05
IDLE_S = 30
UNIT = (
    "The harbour town woke slowly. Fishing boats knocked against the quay while gulls argued over the morning's scraps, "
    "and the baker propped open her door to let the smell of warm rye drift down the cobbles. "
)


def flatten(obj: object, prefix: str = "") -> dict[str, float]:
    """Every numeric leaf of a nested dict as ``a.b.c -> value`` (the ledger's shape is not assumed)."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix[:-1]] = float(obj)
    return out


def compare(a: dict, b: dict) -> list[tuple[str, str, float, float, float]]:
    """Per stage and numeric field: (stage, field, a, b, b - a), the fields that differ, largest absolute difference first."""
    rows = []
    for stage in a.get("stages", {}):
        fa, fb = (
            flatten(a["stages"][stage]),
            flatten(b.get("stages", {}).get(stage, {})),
        )
        for key in sorted(set(fa) | set(fb)):
            x, y = fa.get(key, float("nan")), fb.get(key, float("nan"))
            if x != y:
                rows.append((stage, key, x, y, y - x))
    rows.sort(key=lambda r: -abs(r[4]) if r[4] == r[4] else 0)
    return rows


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())


def _post(url: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def sized_prompt(base: str, target: int) -> tuple[str, int]:
    """Repeat a paragraph (each copy numbered, so nothing is a cached prefix) until the server's own tokenizer counts ``target`` tokens."""
    reps = max(1, target // 24)
    for _ in range(4):
        text = "".join(f"[{i}] {UNIT}" for i in range(reps))
        n = int(
            _post(
                base + "/v1/messages/count_tokens",
                {"model": "default", "messages": [{"role": "user", "content": text}]},
            )["input_tokens"]
        )
        if abs(n - target) <= TOLERANCE * target / 2:
            return text, n
        reps = max(1, int(reps * target / n))
    return text, n


def stage(base: str) -> dict:
    mem = _get(base + "/v1/yunshu/memory")
    if not flatten(mem):
        raise RuntimeError("/v1/yunshu/memory returned no numeric field")
    return mem


def run(model: str, tree: str, port: int, out: Path, env_extra: dict[str, str]) -> int:
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
        **env_extra,
    )
    log = open(out.with_suffix(".log"), "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [sys.executable, "-m", "yunshu_cli", "serve", "--model", model, "--port", str(port), "--no-console"],
        cwd=tree, env=_hermetic.server_env(declared=env), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    result: dict = {"model": model, "tree": tree, "env": env_extra, "stages": {}}
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(base + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited rc={proc.returncode}") from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        result["stages"]["loaded"] = stage(base)
        text, n = sized_prompt(base, TARGET_TOKENS)
        if abs(n - TARGET_TOKENS) > TOLERANCE * TARGET_TOKENS:
            raise RuntimeError(f"prompt is {n} tokens, target {TARGET_TOKENS}")
        resp = _post(
            base + "/v1/chat/completions",
            {
                "model": "default",
                "messages": [
                    {"role": "user", "content": text + "\nSummarise in one line."}
                ],
                "max_tokens": DECODE,
                "temperature": 0,
            },
        )
        usage = resp.get("usage") or {}
        if (
            int(usage.get("prompt_tokens", 0)) < (1 - TOLERANCE) * TARGET_TOKENS
            or int(usage.get("completion_tokens", 0)) < 1
        ):
            raise RuntimeError(f"incomplete request: usage {usage}")
        result["usage"] = usage
        result["stages"]["after_request"] = stage(base)
        time.sleep(IDLE_S)
        result["stages"]["idle_30s"] = stage(base)
        time.sleep(IDLE_S)
        result["stages"]["idle_60s"] = stage(base)
        out.write_text(json.dumps(result, indent=1))
        return 0
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
        out.write_text(json.dumps(result, indent=1))
        print(f"long_memory_probe: {exc!r}", file=sys.stderr)
        return 1
    finally:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--tree")
    ap.add_argument("--out")
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument(
        "--env", action="append", default=[], help="KEY=VALUE for the server"
    )
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.compare:
        x, y = (json.loads(Path(p).read_text()) for p in a.compare)
        for stage_, key, va, vb, d in compare(x, y)[:60]:
            print(f"{stage_:14s} {key:60s} {va:14.4g} {vb:14.4g} {d:+14.4g}")
        return 0
    if not (a.model and a.tree and a.out):
        ap.error("model, --tree and --out are required")
    return run(
        a.model, a.tree, a.port, Path(a.out), dict(kv.split("=", 1) for kv in a.env)
    )


if __name__ == "__main__":
    sys.exit(main())
