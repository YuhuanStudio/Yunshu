"""Job bodies for `yunshu-verify m3sweep` (run through the m3run M3 lane; correctness only, no timing).

    wire   --model M --out F     real server + the SDK wire-contract matrix (tests/support/wire_clients.py)
    agent  --model M --out F     covaudit session (tool loop, cache growth) + concurrent identity vs solo
    units  --model M... --out F  unit tests that skip on a machine without the small checkpoints
    routes --model M [--multi M2 --multi M3] --out F
                                 every gateway route against real servers (route_checks.py)

Every subcommand writes one JSON file (rewritten as it goes) that ends with `"complete": true`
and `"pass": bool`; any exception, missing piece or mismatch is a failure (exit 1). The servers
use ports 18990-18996 (covaudit_session.free_port) and are always kill -9'd.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

STOP_CHARS = ["e", "a", "o", " "]
TOOL_DIALECTS = ("chat", "messages", "responses", "ollama_chat")
SCHEMA_DIALECTS = ("chat", "responses", "ollama_chat", "ollama_generate")
STREAM_USAGE_DIALECTS = ("chat", "completions", "messages", "responses")


# Case: (name, run kwargs, dialects). Greedy-independent: invariants only, never exact text.
def cases():
    d_all = (
        "chat",
        "completions",
        "messages",
        "responses",
        "ollama_chat",
        "ollama_generate",
    )
    return [
        ("basic", dict(max_tokens=32), d_all),
        ("truncate", dict(max_tokens=3), d_all),
        ("stop", dict(max_tokens=48, stop=STOP_CHARS), d_all),
        (
            "tool_required",
            dict(tools=True, tool_choice="required", max_tokens=1500),
            ("chat", "messages", "responses"),
        ),
        (
            "tool_named",
            dict(tools=True, tool_choice="get_weather", max_tokens=1500),
            ("chat", "messages", "responses"),
        ),
        (
            "tool_none",
            dict(tools=True, tool_choice="none", max_tokens=32),
            ("chat", "messages", "responses"),
        ),
        ("tool_auto", dict(tools=True, max_tokens=1500), TOOL_DIALECTS),
        (
            "tool_serial",
            dict(tools=True, tool_choice="required", parallel=False, max_tokens=1500),
            ("chat", "messages", "responses"),
        ),
        ("schema", dict(schema=True, max_tokens=64), SCHEMA_DIALECTS),
    ]


def _ok_json(text, key="a"):
    try:
        v = json.loads(text)
    except ValueError:
        return False
    return isinstance(v, dict) and isinstance(v.get(key), int)


def check_case(name, kw, dialect, stream, out):
    """Problems (strings) in one dialect result; pure, unit-tested with fake `Out`s."""
    bad = []
    mt = kw.get("max_tokens")
    if out.finish == "stop_sequence":  # Anthropic stop_reason when a stop sequence hit
        out.finish = "stop"
    if out.finish not in ("stop", "length", "tool_calls"):
        bad.append(f"finish {out.finish!r}")
    for f in ("prompt", "completion"):
        v = getattr(out, f)
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            bad.append(f"usage.{f}={v!r}")
    if isinstance(out.prompt, int) and out.prompt <= 0:
        bad.append("prompt tokens 0")
    if isinstance(out.completion, int) and mt is not None and out.completion > mt:
        bad.append(f"completion {out.completion} > max_tokens {mt}")
    if out.reasoning is not None and isinstance(out.completion, int):
        if out.reasoning > out.completion:
            bad.append(f"reasoning {out.reasoning} > completion {out.completion}")
    if (
        out.cached is not None
        and isinstance(out.prompt, int)
        and out.cached > out.prompt
    ):
        bad.append(f"cached {out.cached} > prompt {out.prompt}")
    empty = not (out.text or out.thinking or out.tools)
    if name == "basic" and empty:
        bad.append("empty answer")
    if name == "truncate":
        if out.finish != "length":
            bad.append(f"max_tokens=3 finished {out.finish!r}, want length")
        if out.completion not in (None, 3) and isinstance(out.completion, int):
            if out.completion != 3:
                bad.append(f"completion {out.completion} != 3")
    # Stop strings apply to the answer, not inside reasoning (engine: `not in_think`), so a
    # Qwen3.5 reply that reasoned (usage.reasoning_tokens > 0) is not checked.
    if (
        name == "stop"
        and out.finish == "stop"
        and not out.thinking
        and not out.reasoning
    ):
        hit = [s for s in STOP_CHARS if s in out.text]
        if hit:
            bad.append(f"stop sequence leaked into text: {hit} {out.text[:40]!r}")
    if name in ("tool_required", "tool_named", "tool_serial"):
        if not out.tools:
            bad.append("forced tool call missing")
        for n, a in out.tools:
            if (
                n != "get_weather"
                or not isinstance(a, dict)
                or not isinstance(a.get("city"), str)
            ):
                bad.append(f"bad tool call {n!r} {a!r}")
        if out.tools and out.finish != "tool_calls":
            bad.append(f"tool call finished {out.finish!r}")
        if name == "tool_serial" and len(out.tools) > 1:
            bad.append(f"parallel_tool_calls=false gave {len(out.tools)} calls")
    if name == "tool_none" and out.tools:
        bad.append("tool_choice none produced a tool call")
    if name == "tool_auto":
        for n, a in out.tools:
            if n != "get_weather" or not isinstance(a, dict):
                bad.append(f"bad tool call {n!r} {a!r}")
    if name == "schema" and out.finish == "stop" and not _ok_json(out.text):
        bad.append(f"schema answer is not {{a:int}} JSON: {out.text[:60]!r}")
    return bad


def compare_stream(name, dialect, a, b):
    """Stream and non-stream runs of the same request must count the prompt alike."""
    if dialect not in STREAM_USAGE_DIALECTS or name in ("tool_auto",):
        return []
    if a.prompt is not None and b.prompt is not None and a.prompt != b.prompt:
        return [f"prompt tokens stream {b.prompt} != non-stream {a.prompt}"]
    return []


# Not tested (documented divergence): a single-model server answers any `model` name, and
# /v1/messages without max_tokens is accepted (the real API answers 400/404).
ERROR_REQUESTS = [
    ("chat no messages", "/v1/chat/completions", {"model": "{m}"}, "openai"),
    (
        "chat bad max_tokens",
        "/v1/chat/completions",
        {
            "model": "{m}",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": -5,
        },
        "openai",
    ),
    ("completions no prompt", "/v1/completions", {"model": "{m}"}, "openai"),
]


def check_error(label, status, body, shape):
    if not 400 <= status < 500:
        return [f"{label}: status {status}, want 4xx"]
    if not isinstance(body, dict) or not isinstance(body.get("error"), (dict, str)):
        return [f"{label}: body without error object: {str(body)[:80]}"]
    e = body["error"]
    if shape == "anthropic":
        if (
            body.get("type") != "error"
            or not isinstance(e, dict)
            or not e.get("type")
            or not e.get("message")
        ):
            return [f"{label}: not the Anthropic error shape: {str(body)[:100]}"]
    elif isinstance(e, dict) and not e.get("message"):
        return [f"{label}: error without message: {str(body)[:100]}"]
    return []


KNOWN_GAPS: dict[str, str] = {}  # none open: every wire problem fails the sweep


def classify(failure, grammar):
    """Known-gap id of a wire failure line, or None (pure); nothing is excused today."""
    return None


def write(path, d):
    """One JSON line: gpuq --expect-complete (since 2026-10-20) looks for a line that is a record
    with complete=true, and an indented file never had one, so every sweep failed its wait."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, ensure_ascii=False, default=str) + "\n")


def routes_online() -> bool:
    """Route-check servers may reach the Hugging Face Hub (the download check fetches one README).
    Set YUNSHU_ROUTES_OFFLINE=1 to keep them offline: that check then skips and the run reports
    the download routes as unverified."""
    return os.environ.get("YUNSHU_ROUTES_OFFLINE") != "1"


def start_server(model, label, sets=(), online=False, token=None, timeout=None):
    from covaudit_session import Srv

    home = Path(os.environ.get("HOME", "/tmp")) / f"m3sweep-{label}"
    cand = Path(sys.executable).parent / "yunshu"
    if "COVAUDIT_BIN" not in os.environ and cand.exists():
        os.environ["COVAUDIT_BIN"] = str(cand)
    log = home / "server.log"
    log.unlink(missing_ok=True)  # a stale log's load failures must not fail this server
    if token:  # admin routes need the static token; the readiness probe presents it too
        sets = [*sets, f"YUNSHU_AUTH_TOKEN={token}"]
    srv = Srv(
        model, str(ROOT / "python"), home, log, list(sets), online=online, token=token
    )
    srv.wait_ready(timeout)
    return srv


def cmd_wire(a):
    import anthropic
    import httpx
    import openai

    sys.path.insert(0, str(ROOT))
    from tests.support import wire_clients as wc

    res = {
        "kind": "wire",
        "model": a.model,
        "rows": [],
        "failures": [],
        "complete": False,
    }
    srv = None
    try:
        sets = ["YUNSHU_APC_DISK=0"] + (["YUNSHU_TOOL_GRAMMAR=1"] if a.grammar else [])
        srv = start_server(a.model, "wire-g" if a.grammar else "wire", sets)
        wc.MODEL = srv.model_id
        http = httpx.Client(base_url=srv.url, timeout=300)
        cl = wc.Clients.__new__(wc.Clients)
        cl.http = http
        cl.oa = openai.OpenAI(
            base_url=srv.url + "/v1", api_key="x", max_retries=0, timeout=300
        )
        cl.an = anthropic.Anthropic(
            base_url=srv.url, api_key="x", max_retries=0, timeout=300
        )
        for name, kw, dialects in cases():
            if a.grammar and not name.startswith("tool"):
                continue
            for dialect in dialects:
                outs = {}
                for stream in (False, True):
                    tag = f"{name}/{dialect}/{'stream' if stream else 'json'}"
                    try:
                        o = wc.run(cl, dialect, stream=stream, **kw)
                        outs[stream] = o
                        bad = check_case(name, kw, dialect, stream, o)
                        row = {
                            "case": tag,
                            "finish": o.finish,
                            "prompt": o.prompt,
                            "completion": o.completion,
                            "tools": len(o.tools),
                        }
                    except Exception as e:  # noqa: BLE001  fail closed, keep going
                        body = getattr(getattr(e, "response", None), "text", "") or ""
                        bad = [
                            f"{type(e).__name__}: {str(e)[:200]}"
                            + (f" body={body[:200]!r}" if body else "")
                        ]
                        row = {"case": tag}
                    row["problems"] = bad
                    res["rows"].append(row)
                    res["failures"] += [f"{tag}: {b}" for b in bad]
                    print(f"{tag} {'FAIL ' + str(bad) if bad else 'ok'}", flush=True)
                if len(outs) == 2:
                    for b in compare_stream(name, dialect, outs[False], outs[True]):
                        res["failures"].append(f"{name}/{dialect}: {b}")
                        print(f"{name}/{dialect} FAIL {b}", flush=True)
            write(a.out, res)
        for label, path, body, shape in [] if a.grammar else ERROR_REQUESTS:
            body = json.loads(json.dumps(body).replace("{m}", srv.model_id))
            headers = {"x-api-key": "x", "anthropic-version": "2023-06-01"}
            try:
                r = http.post(path, json=body, headers=headers)
                try:
                    j = r.json()
                except ValueError:
                    j = r.text
                bad = check_error(label, r.status_code, j, shape)
            except Exception as e:  # noqa: BLE001
                bad = [f"{label}: {type(e).__name__}: {e}"]
            res["failures"] += bad
            print(f"error {label} {'FAIL ' + str(bad) if bad else 'ok'}", flush=True)
        # the server must still be alive and answering after every case
        if srv.proc.poll() is not None:
            res["failures"].append(f"server died rc={srv.proc.returncode}")
        elif httpx.get(srv.url + "/health/ready", timeout=10).status_code != 200:
            res["failures"].append("server not ready after the matrix")
    except BaseException as e:  # noqa: BLE001
        res["failures"].append(f"{type(e).__name__}: {e}")
        traceback.print_exc()
    finally:
        if srv:
            res["server_log_tail"] = srv.log_tail(30)
            srv.kill()
    gaps = {}
    kept = []
    for f in res["failures"]:
        g = classify(f, a.grammar)
        (gaps.setdefault(g, []).append(f) if g else kept.append(f))
    res["known_gaps"] = {
        g: {"what": KNOWN_GAPS[g], "count": len(v)} for g, v in gaps.items()
    }
    res["failures"] = kept
    res["complete"] = True
    res["pass"] = not res["failures"] and len(res["rows"]) > 0
    write(a.out, res)
    print(
        "RESULT",
        "PASS" if res["pass"] else "FAIL",
        len(res["failures"]),
        "failures",
        flush=True,
    )
    for f in res["failures"]:
        print("FAIL:", f, flush=True)
    return 0 if res["pass"] else 1


def run_sub(cmd, label):
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    tail = (p.stdout + p.stderr)[-1500:]
    print(tail, flush=True)
    return {"step": label, "rc": p.returncode, "tail": tail}


def structural_session_problems(rows, turns):
    """Model-quality-independent checks of a session run: every stream ended, no tool markup in
    text, every tool call is a parsed object with a file_path, the cache grows request over
    request. (The strict judge also demands the right file per turn and the needles.)"""
    by = {r["req"]: r for r in rows if r.get("kind") == "req"}
    if len(by) < turns + 1:
        return [f"only {len(by)} of {turns + 1} requests ran"]
    bad = []
    for k, r in sorted(by.items()):
        if not r.get("ended"):
            bad.append(f"req{k}: stream did not end")
        if "<tool_call>" in r["text"] or "<function=" in r["text"]:
            bad.append(f"req{k}: tool markup leaked into text")
        for c in r["tool_calls"]:
            if not isinstance(c["input"], dict) or "file_path" not in c["input"]:
                bad.append(
                    f"req{k}: malformed tool call {c['name']} {str(c['input'])[:40]}"
                )
    for k in range(2, max(by) + 1):
        if k in by and k - 1 in by:
            u = by[k - 1]["usage"]
            tot = (
                (u.get("input_tokens") or 0)
                + (u.get("cache_read_input_tokens") or 0)
                + (u.get("cache_creation_input_tokens") or 0)
            )
            got = int(by[k]["usage"].get("cache_read_input_tokens") or 0)
            if got < int(0.85 * tot):
                bad.append(
                    f"req{k}: cached {got} < 85% of request {k - 1}'s prompt {tot}"
                )
    return bad


def lenient_conc_problems(stdout, rc):
    """Failures of a concurrent run that do not depend on the model answering correctly:
    errors, crashes and any concurrent output that differs from its solo output."""
    keep = ("differs from solo", "error", "no solo", "Error")
    judged = [
        ln[len("JUDGE FAIL:") :].strip()
        for ln in stdout.splitlines()
        if ln.startswith("JUDGE FAIL:")
    ]
    bad = [j for j in judged if any(k in j for k in keep)]
    if rc != 0 and not judged:
        bad.append(f"conc run rc={rc} without a verdict")
    return bad


def cmd_agent(a):
    res = {
        "kind": "agent",
        "model": a.model,
        "strict": a.strict,
        "steps": [],
        "failures": [],
        "complete": False,
    }
    out = Path(a.out)
    d = out.parent / (out.stem + "-work")
    d.mkdir(parents=True, exist_ok=True)
    py, src = sys.executable, str(ROOT / "python")
    cand = Path(sys.executable).parent / "yunshu"
    if "COVAUDIT_BIN" not in os.environ and cand.exists():
        os.environ["COVAUDIT_BIN"] = str(cand)
    home = os.environ.get("HOME", str(d))
    turns = 3
    s = run_sub(
        [
            py,
            str(HERE / "covaudit_session.py"),
            "run",
            "--model",
            a.model,
            "--src",
            src,
            "--out",
            str(d / "session.jsonl"),
            "--home",
            f"{home}/m3sweep-sess",
            "--turns",
            str(turns),
            "--file-tokens",
            "1200",
            "--max-tokens",
            "160",
        ],
        "session-messages",
    )
    res["steps"].append(s)
    if a.strict:
        if s["rc"] != 0:
            res["failures"].append(f"session-messages rc={s['rc']}")
    else:
        try:
            rows = [
                json.loads(x) for x in (d / "session.jsonl").read_text().splitlines()
            ]
            res["failures"] += [
                f"session: {b}" for b in structural_session_problems(rows, turns)
            ]
        except Exception as e:  # noqa: BLE001
            res["failures"].append(f"session rows unreadable: {e}")
    write(a.out, res)
    s = run_sub(
        [
            py,
            str(HERE / "covaudit_conc.py"),
            "run",
            "--model",
            a.model,
            "--src",
            src,
            "--out",
            str(d / "conc.jsonl"),
            "--home",
            f"{home}/m3sweep-conc",
            "--long-tokens",
            "2500",
            "--mid-tokens",
            "800",
        ],
        "conc-identity",
    )
    res["steps"].append(s)
    if a.strict:
        if s["rc"] != 0:
            res["failures"].append(f"conc-identity rc={s['rc']}")
    else:
        res["failures"] += [
            f"conc: {b}" for b in lenient_conc_problems(s["tail"], s["rc"])
        ]
    res["complete"] = True
    res["pass"] = not res["failures"]
    write(a.out, res)
    print("RESULT", "PASS" if res["pass"] else "FAIL", flush=True)
    return 0 if res["pass"] else 1


KEY_PACKAGES = (
    "openai",
    "anthropic",
    "httpx",
    "httpx2",
    "fastapi",
    "starlette",
    "uvicorn",
    "pydantic",
    "mlx",
    "mlx-lm",
    "mlx-vlm",
    "transformers",
    "tokenizers",
    "llguidance",
    "numpy",
)


def norm(n):
    return n.lower().replace("_", "-").replace(".", "-")


def locked_versions(lock_text):
    import tomllib

    return {
        norm(p["name"]): p["version"]
        for p in tomllib.loads(lock_text).get("package", [])
    }


def same_build(a: str, b: str) -> bool:
    """Equal versions, or the same source build of a git-pinned package: two dev builds of one commit
    differ only in the build date in the dev number, so the M3 and the machine that wrote uv.lock never
    agree on it (12-17: m3sweep env failed on exactly that, same commit 14dc9c67 built on 12-13 and 12-14)."""
    if a == b:
        return True
    if "+" not in a or "+" not in b:
        return False
    (pa, ra), (pb, rb) = a.split("+", 1), b.split("+", 1)
    return ra == rb and pa.split(".dev", 1)[0] == pb.split(".dev", 1)[0]


def lock_mismatches(locked, installed, required=()):
    """Packages the lock pins that are installed at another version (absent ones are extras)."""
    return {
        n: (v, installed.get(n))
        for n, v in locked.items()
        if (n in installed and not same_build(installed[n], v))
        or (n in required and n not in installed)
    }


def installed_versions():
    from importlib import metadata

    return {
        norm(d.metadata["Name"]): d.version
        for d in metadata.distributions()
        if d.metadata["Name"]
    }


def uv_binary():
    import pwd
    import shutil

    for c in (
        shutil.which("uv"),
        os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".local/bin/uv"),
    ):
        if c and os.path.exists(c):
            return c
    return None


def cmd_env(a):
    """Make the venv match this commit's uv.lock (as m3run does) and record the SDK versions."""
    res = {"kind": "env", "failures": [], "complete": False}
    lock = ROOT / "uv.lock"
    locked = locked_versions(lock.read_text())
    import tomllib

    from packaging.requirements import Requirement

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    required = {norm(Requirement(d).name) for d in project["dependencies"]}
    # This sweep exercises optional audio/vision routes as well as core inference.
    for extra, dependencies in project.get("optional-dependencies", {}).items():
        for dependency in dependencies:
            req = Requirement(dependency)
            if req.marker is None or req.marker.evaluate({"extra": extra}):
                required.add(norm(req.name))
    mism = lock_mismatches(locked, installed_versions(), required)
    res["mismatch_before"] = mism
    print("lock mismatches before:", mism, flush=True)
    if mism and a.sync:
        uv = uv_binary()
        if not uv:
            res["failures"].append("venv differs from uv.lock and uv is not available")
        else:
            cmd = [
                uv,
                "sync",
                "-q",
                "--frozen",
                "--all-extras",
                "--dev",
                "--project",
                str(ROOT),
            ]
            print("$", " ".join(cmd), flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True)
            print((p.stdout + p.stderr)[-1500:], flush=True)
            if p.returncode:
                res["failures"].append(f"uv sync rc={p.returncode}")
            blob = subprocess.run(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD:uv.lock"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if blob and not p.returncode:
                (Path(sys.prefix) / ".m5-lock-sha").write_text(blob + "\n")
    inst = installed_versions()
    mism = lock_mismatches(locked, inst, required)
    res["mismatch_after"] = mism
    res["versions"] = {n: inst.get(n) for n in KEY_PACKAGES}
    res["locked"] = {n: locked.get(n) for n in KEY_PACKAGES}
    if mism:
        res["failures"].append(
            f"venv still differs from uv.lock: {dict(list(mism.items())[:8])}"
        )
    res["complete"] = True
    res["pass"] = not res["failures"]
    write(a.out, res)
    print("RESULT", "PASS" if res["pass"] else "FAIL", res["versions"], flush=True)
    return 0 if res["pass"] else 1


UNIT_FILES = [
    "tests/unit/test_model_card.py",
    "tests/unit/test_model_card_gateway.py",
    "tests/unit/test_json_schema_llguidance.py",
    "tests/unit/test_tool_call_grammar.py",
    "tests/unit/test_cfg_constraint_support.py",
    "tests/unit/test_json_engine_choice.py",
]


def parse_pytest_summary(text):
    """(passed, failed, skipped) from pytest's last line; None when there is no summary."""
    import re

    last = [
        ln for ln in text.splitlines() if re.search(r"\d+ (passed|failed|error)", ln)
    ]
    if not last:
        return None
    g = lambda k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", last[-1])) else 0  # noqa: E731
    return g("passed"), g("failed") + g("error"), g("skipped")


def skipped_models(text, models):
    """SKIPPED lines that name a checkpoint the job supplied (a skip there is a lane defect)."""
    names = [Path(m).name for m in models]
    return [
        ln[:160]
        for ln in text.splitlines()
        if ln.startswith("SKIPPED") and any(n in ln for n in names)
    ]


def cmd_units(a):
    res = {"kind": "units", "models": a.model, "failures": [], "complete": False}
    roots = {str(Path(m).parent) for m in a.model}
    if len(roots) != 1:
        raise SystemExit(f"models must share one root: {roots}")
    env = dict(os.environ, YUNSHU_TEST_MODELS=roots.pop())
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        *UNIT_FILES,
    ]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    text = p.stdout + p.stderr
    print(text[-4000:], flush=True)
    summ = parse_pytest_summary(text)
    res["summary"] = summ
    res["tail"] = text[-3000:]
    missed = skipped_models(text, a.model)
    if missed:
        res["failures"].append(
            f"tests skipped for a model the sweep supplied: {missed}"
        )
    if p.returncode != 0 or summ is None or summ[1]:
        res["failures"].append(f"pytest rc={p.returncode} summary={summ}")
    elif summ[0] == 0:
        res["failures"].append("no test ran")
    res["complete"] = True
    res["pass"] = not res["failures"]
    write(a.out, res)
    print("RESULT", "PASS" if res["pass"] else "FAIL", flush=True)
    return 0 if res["pass"] else 1


def run_route_checks(ctx, needs, only, res, srv, tag=""):
    """Run every registered check with this `needs` (one server); results land in `res`."""
    import route_checks as rc

    for name, chk in rc.REGISTRY.items():
        if chk.needs != needs or (only and name not in only):
            continue
        t0 = time.monotonic()
        row = {"needs": needs, "routes": list(chk.routes)}
        key = f"{name}@{tag}" if tag else name
        try:
            if srv.proc.poll() is not None:
                raise RuntimeError(
                    f"server died rc={srv.proc.returncode} before {name}"
                )
            chk.fn(ctx)
            row["status"] = "pass"
        except rc.Skip as e:
            row.update(status="skip", detail=str(e))
        except BaseException as e:  # noqa: BLE001  fail closed, keep going
            row.update(status="fail", detail=f"{type(e).__name__}: {str(e)[:2000]}")
            row["trace"] = traceback.format_exc()[-1200:]
        row["served"] = bool(chk.served and not getattr(ctx, "downgraded", False))
        if hasattr(ctx, "downgraded"):
            ctx.downgraded = False
        row["seconds"] = round(time.monotonic() - t0, 1)
        res["checks"][key] = row
        if row["status"] == "fail":
            res["failures"].append(f"{key}: {row['detail']}")
        print(f"check {key}: {row['status']} {row.get('detail', '')[:200]}", flush=True)
        write(res["_out"], res)


# The single-model server runs with a token: the admin routes (keys, logs, downloads, config)
# are denied without one. Bare `ctx.http` calls carry it too (the multi server tests auth itself).
ROUTES_MAIN_TOKEN = "routes-main-token-xyz"


def routes_make_ctx(srv, token, kind, model_id=None):
    import anthropic
    import httpx
    import openai
    import route_checks as rc

    hdr = {"Authorization": f"Bearer {token}"} if token and kind != "multi" else {}
    http = httpx.Client(base_url=srv.url, timeout=300, headers=hdr)
    return rc.Ctx(
        url=srv.url,
        token=token or "",
        model=model_id or srv.model_id,
        kind=kind,
        http=http,
        oa=openai.OpenAI(
            base_url=srv.url + "/v1", api_key=token or "x", max_retries=0, timeout=300
        ),
        an=anthropic.Anthropic(
            base_url=srv.url, api_key=token or "x", max_retries=0, timeout=300
        ),
        log_tail=srv.log_tail,
        home=str(srv.home),
        online=routes_online(),
    )


def _embed_reference_fn(model):
    """Official-recipe vectors (scripts/research/embed_reference.py), computed once per text set
    in this job's own process, independent of the served engine."""

    def fn(texts):
        from embed_reference import reference_embed

        return reference_embed(model, list(texts))

    return fn


def _gemma2_reference_fns(model):
    """Official sentence-transformers vectors for EmbeddingGemma 2 (CPU torch, no MLX), as
    (items -> vectors, (text, task) -> vector)."""

    def fn(items):
        from egemma2_reference import reference_embed

        return reference_embed(model, list(items))

    def task_fn(text, task):
        from egemma2_reference import reference_embed

        return reference_embed(model, [text], task=task)[0]

    return fn, task_fn


def route_registry():
    """Initialize registrations before importing their mutually dependent helpers."""
    import route_checks

    return route_checks.REGISTRY


def cmd_routes(a):
    """Every registered route against real servers (scripts/research/route_checks.py): each --model
    in the default configuration (one server after the other: the ports are few), and, with
    --multi, a token-protected multi-model server with a fake SearXNG / MCP backend."""
    import httpx

    registry = route_registry()
    only = set(a.only.split(",")) if a.only else None
    if only and only - registry.keys():
        raise ValueError(f"Unknown route checks: {sorted(only - registry.keys())}")
    os.environ.setdefault("COVAUDIT_PORT_LO", "18994")  # servers on 18994-18996 only
    res = {
        "kind": "routes",
        "models": a.model,
        "multi": a.multi,
        "checks": {},
        "failures": [],
        "notes": {},
        "complete": False,
        "_out": a.out,
    }
    for model in a.model or []:
        name = Path(model).name
        srv = None
        try:
            srv = start_server(
                model,
                "routes",
                ["YUNSHU_APC_DISK=0"],
                online=routes_online(),
                token=ROUTES_MAIN_TOKEN,
            )
            kind = "vlm" if "Qwen3.5" in model else "text"
            ctx = routes_make_ctx(srv, ROUTES_MAIN_TOKEN, kind)
            run_route_checks(ctx, "main", only, res, srv, name)
            res["notes"][name] = ctx.notes
            if srv.proc.poll() is not None:
                res["failures"].append(f"{name}: server died rc={srv.proc.returncode}")
            elif httpx.get(srv.url + "/health/ready", timeout=10).status_code != 200:
                res["failures"].append(f"{name}: server not ready after the checks")
        except BaseException as e:  # noqa: BLE001
            res["failures"].append(f"{name}: {type(e).__name__}: {e}")
            traceback.print_exc()
        finally:
            if srv:
                res.setdefault("server_log_tail", {})[name] = srv.log_tail(30)
                srv.kill()
    shared: dict = {}
    for spec in a.media:
        needs, _, model = spec.partition("=")
        name = f"{needs}:{Path(model).name}"
        srv = None
        try:
            srv = start_server(model, f"routes-{needs}", [], online=routes_online())
            ctx = routes_make_ctx(srv, "", needs)
            ctx.shared = shared
            if needs == "embed":
                ctx.fixtures["embed_reference"] = _embed_reference_fn(model)
            if needs == "embed2":
                fn, task_fn = _gemma2_reference_fns(model)
                ctx.fixtures["embed_reference"] = fn
                ctx.fixtures["embed_reference_task"] = task_fn
            run_route_checks(ctx, needs, only, res, srv, name)
            res["notes"][name] = ctx.notes
            if srv.proc.poll() is not None:
                res["failures"].append(f"{name}: server died rc={srv.proc.returncode}")
        except BaseException as e:  # noqa: BLE001
            res["failures"].append(f"{name}: {type(e).__name__}: {e}")
            traceback.print_exc()
        finally:
            if srv:
                res.setdefault("server_log_tail", {})[name] = srv.log_tail(30)
                srv.kill()
    if a.multi:
        srv = fake = None
        try:
            token = "routes-token-xyz"
            home = Path(os.environ.get("HOME", "/tmp")) / "m3sweep-routes-multi"
            mdir = home / "models"
            mdir.mkdir(parents=True, exist_ok=True)
            for m in a.multi:
                link = mdir / Path(m).name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(m)
            from covaudit_session import Srv, free_port
            from route_checks_tools import FakeBackend

            fake = FakeBackend(free_port())
            # srt: this Mac's build disk, or the laptop's checkout (gpuq runs M3 jobs in a worktree
            # under it; the build disk is not mounted there): .m3-tools/srt, set up once with
            # `npm install @anthropic-ai/sandbox-runtime` in that directory
            for srt_bin in (
                str(host.SRT_BIN),
                *(
                    str(d / ".m3-tools/srt/node_modules/.bin")
                    for d in (ROOT, *ROOT.parents)
                ),
            ):
                if Path(srt_bin, "srt").exists():
                    if srt_bin not in os.environ["PATH"]:
                        os.environ["PATH"] = (
                            f"{srt_bin}:/opt/homebrew/bin:" + os.environ["PATH"]
                        )
                    break
            cand = Path(sys.executable).parent / "yunshu"
            if "COVAUDIT_BIN" not in os.environ and cand.exists():
                os.environ["COVAUDIT_BIN"] = str(cand)
            (home / "server.log").unlink(missing_ok=True)
            srv = Srv(
                a.multi[0],
                str(ROOT / "python"),
                home,
                home / "server.log",
                [
                    f"YUNSHU_AUTH_TOKEN={token}",
                    "YUNSHU_APC_DISK=0",
                    # console_backend_gaps reads the opt-in persisted request history
                    "YUNSHU_SERVE_LOG=1",
                    f"YUNSHU_SERVE_LOG_DIR={home / 'history'}",
                    f"YUNSHU_SEARXNG_URL={fake.url}",
                    "YUNSHU_WEB_SEARCH_PROVIDER=searxng",
                    # every web_search check counts the fake's searches; the checks share one prompt, so the
                    # query cache answered the Responses check without reaching the fake (12-05)
                    "YUNSHU_WEB_SEARCH_CACHE_TTL=0",
                    # mcp_connector names the fake backend's /mcp on 127.0.0.1: request-named MCP
                    # servers are blocked from private addresses unless this is set
                    "YUNSHU_MCP_CONNECTOR_ALLOW_PRIVATE=1",
                    # /v1/containers needs code execution; srt must be on PATH (see below)
                    "YUNSHU_CODE_EXECUTION=1",
                    f"YUNSHU_CODE_EXECUTION_ROOT={home / 'sandbox'}",
                    # the MCP client connects to scripts/research/agent_compat/tiny_mcp.py (stdio)
                    "YUNSHU_MCP_SERVERS="
                    + json.dumps(
                        [
                            {
                                "id": "tiny",
                                "transport": "stdio",
                                "command": sys.executable,
                                "args": [
                                    str(
                                        ROOT
                                        / "scripts/research/agent_compat/tiny_mcp.py"
                                    )
                                ],
                            }
                        ]
                    ),
                ],
                models_dir=str(mdir),
                token=token,
                online=routes_online(),
            )
            srv.wait_ready()
            ctx = routes_make_ctx(srv, token, "multi")
            ids = [
                m["id"]
                for m in ctx.http.get("/v1/models", headers=ctx.auth()).json()["data"]
            ]
            ctx.mm_models = sorted(ids)
            ctx.model = Path(a.multi[0]).name
            ctx.fake = fake
            # console_registration_cancel registers a second copy of a real checkpoint and cancels
            # its load; the larger of the two multi models loads slowly enough to be cancelled
            ctx.notes["console_model_path"] = str(Path(a.multi[-1]).resolve())
            run_route_checks(ctx, "multi", only, res, srv, "multi")
            res["notes"]["multi"] = ctx.notes
        except BaseException as e:  # noqa: BLE001
            res["failures"].append(f"multi server: {type(e).__name__}: {e}")
            traceback.print_exc()
        finally:
            if fake:
                fake.close()
            if srv:
                res["multi_log_tail"] = srv.log_tail(30)
                srv.kill()
    res.pop("_out")
    res["verified_routes"] = sorted(
        {
            r
            for row in res["checks"].values()
            if row["status"] == "pass"
            for r in row["routes"]
        }
    )
    res["verified_served_routes"] = sorted(
        {
            r
            for row in res["checks"].values()
            if row["status"] == "pass" and row.get("served")
            for r in row["routes"]
        }
    )
    res["complete"] = True
    res["pass"] = not res["failures"] and bool(res["checks"])
    write(a.out, res)
    print(
        "RESULT",
        "PASS" if res["pass"] else "FAIL",
        len(res["failures"]),
        "failures",
        flush=True,
    )
    for f in res["failures"]:
        print("FAIL:", f, flush=True)
    return 0 if res["pass"] else 1


def make_speech_fixture(tts_model, res):
    """The spoken phrase of the omni checks, made by a real Qwen3-TTS server (WAV, validated).
    Returns the WAV bytes; raises on anything short of a 0.5+ s 16-bit WAV."""
    import io
    import wave

    import httpx
    from route_checks_omni import PHRASE

    srv = start_server(tts_model, "omni-tts", ["YUNSHU_APC_DISK=0"])
    try:
        r = httpx.post(
            srv.url + "/v1/audio/speech",
            json={
                "model": srv.model_id,
                "input": PHRASE,
                "voice": "ethan",
                "response_format": "wav",
            },
            timeout=600,
        )
        if r.status_code != 200:
            raise RuntimeError(f"TTS fixture: {r.status_code} {r.text[:200]}")
        with wave.open(io.BytesIO(r.content)) as w:
            secs = w.getnframes() / w.getframerate()
            if secs < 0.5 or w.getsampwidth() != 2:
                raise RuntimeError(
                    f"TTS fixture too short / not 16-bit: {secs:.2f}s {w.getsampwidth()}B"
                )
        res["notes"]["speech_fixture_seconds"] = round(secs, 2)
        return r.content
    finally:
        srv.kill()


def cmd_omni(a):
    """Omni checks on real servers. small: Gemma 4 E2B alone (audio / image / video in) and then
    with ASR + TTS in a multi-model server (Realtime voice cascade). native: Qwen3-Omni
    (Thinker + Talker) with native Realtime speech (M5, not the laptop). Needs --tts for the
    spoken fixture, made first by the TTS server (one server at a time)."""
    import route_checks as rc

    only = set(a.only.split(",")) if a.only else None
    os.environ.setdefault("COVAUDIT_PORT_LO", "18994")
    target = a.model
    res = {
        "kind": "omni",
        "mode": a.mode,
        "models": [target, a.tts, *a.asr],
        "checks": {},
        "failures": [],
        "notes": {},
        "complete": False,
        "_out": a.out,
    }
    try:
        wav = make_speech_fixture(a.tts, res)
    except BaseException as e:  # noqa: BLE001  no fixture, no omni verdict: stop at once
        res["failures"].append(f"speech fixture: {type(e).__name__}: {e}")
        res.pop("_out")
        write(a.out, res)
        print("FAIL: speech fixture:", e, flush=True)
        return 1
    fixtures = {"speech_wav": wav}
    needs = "omni" if a.mode == "small" else "native"
    srv = None
    name = Path(target).name
    try:
        sets = ["YUNSHU_APC_DISK=0"]
        if a.mode == "native":
            sets.append("YUNSHU_REALTIME_OMNI=on")
        srv = start_server(target, "omni", sets)
        ctx = routes_make_ctx(srv, "", "vlm")
        ctx.fixtures = fixtures
        run_route_checks(ctx, needs, only, res, srv, name)
        res["notes"][name] = ctx.notes
        if srv.proc.poll() is not None:
            res["failures"].append(f"{name}: server died rc={srv.proc.returncode}")
    except BaseException as e:  # noqa: BLE001
        res["failures"].append(f"{name}: {type(e).__name__}: {e}")
        traceback.print_exc()
    finally:
        if srv:
            res.setdefault("server_log_tail", {})[name] = srv.log_tail(30)
            srv.kill()
    if a.mode == "small" and a.asr:
        srv = None
        token = "omni-token-xyz"
        try:
            home = Path(os.environ.get("HOME", "/tmp")) / "m3sweep-omni-cascade"
            mdir = home / "models"
            mdir.mkdir(parents=True, exist_ok=True)
            for m in (target, *a.asr, a.tts):
                link = mdir / Path(m).name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(m)
            from covaudit_session import Srv

            (home / "server.log").unlink(missing_ok=True)
            srv = Srv(
                target,
                str(ROOT / "python"),
                home,
                home / "server.log",
                ["YUNSHU_APC_DISK=0", f"YUNSHU_AUTH_TOKEN={token}"],
                models_dir=str(mdir),
                token=token,
            )
            srv.wait_ready()
            ctx = routes_make_ctx(srv, token, "multi", model_id=name)
            ctx.fixtures = fixtures
            for m in (
                target,
                *a.asr,
                a.tts,
            ):  # the chat model too: the socket does not load it
                r = ctx.http.post(
                    "/v1/models/load",
                    json={"model": Path(m).name},
                    headers=ctx.auth(),
                    timeout=600,
                )
                if r.status_code != 200:
                    raise RuntimeError(
                        f"load {Path(m).name}: {r.status_code} {r.text[:200]}"
                    )
            run_route_checks(ctx, "cascade", only, res, srv, "cascade")
            res["notes"]["cascade"] = ctx.notes
        except BaseException as e:  # noqa: BLE001
            res["failures"].append(f"cascade server: {type(e).__name__}: {e}")
            traceback.print_exc()
        finally:
            if srv:
                res["cascade_log_tail"] = srv.log_tail(30)
                srv.kill()
    res.pop("_out")
    # native mode runs one Qwen3-Omni server: the cascade checks (ASR + TTS beside a chat model) belong to the small mode
    want = {
        n
        for n, c in rc.REGISTRY.items()
        if c.needs == needs or (a.mode == "small" and c.needs == "cascade")
    }
    if only:
        want &= only
    res["missing_checks"] = sorted(
        w for w in want if not any(k.startswith(w) for k in res["checks"])
    )
    res["failures"] += [f"check never ran: {m}" for m in res["missing_checks"]]
    # fail closed: a skipped omni check is no evidence (only the video check may skip: it needs
    # ffmpeg, which the laptop may not have; the skip is then reported, not hidden)
    res["failures"] += [
        f"{k}: skipped ({row.get('detail')})"
        for k, row in res["checks"].items()
        if row["status"] == "skip" and not k.startswith("omni_video_in")
    ]
    res["verified_routes"] = sorted(
        {
            r
            for row in res["checks"].values()
            if row["status"] == "pass"
            for r in row["routes"]
        }
    )
    res["complete"] = True
    res["pass"] = not res["failures"] and bool(res["checks"])
    write(a.out, res)
    print(
        "RESULT",
        "PASS" if res["pass"] else "FAIL",
        len(res["failures"]),
        "failures",
        flush=True,
    )
    for f in res["failures"]:
        print("FAIL:", f, flush=True)
    return 0 if res["pass"] else 1


def build_parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("wire", "agent", "units", "env", "routes"):
        p = sub.add_parser(n)
        if n == "routes":
            p.add_argument("--multi", action="append", default=[])
            p.add_argument(
                "--media",
                action="append",
                default=[],
                help="NEEDS=MODEL: tts asr ocr image embed embed2",
            )
            p.add_argument("--only")
        if n == "agent":
            p.add_argument("--strict", action="store_true")
        if n == "wire":
            p.add_argument("--grammar", action="store_true")
        if n == "env":
            p.add_argument("--sync", action="store_true")
        p.add_argument("--out", required=True)
        p.add_argument(
            "--model",
            required=(n in ("wire", "agent")),
            action="append" if n in ("units", "routes") else "store",
        )
    p = sub.add_parser("omni")
    p.add_argument("--mode", choices=("small", "native"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tts", required=True)
    p.add_argument("--asr", action="append", default=[])
    p.add_argument("--only")
    p.add_argument("--out", required=True)
    return ap


def bypass_proxy_for_loopback():
    """The helper is a laptop with a system proxy (127.0.0.1:1082): httpx and the SDKs read it from the macOS
    settings, so a job's loopback requests could go through the proxy app and answer an empty 503 while it was
    down (wire-q35-08b, 12-07). Loopback never goes through a proxy."""
    keep = ["127.0.0.1", "localhost", "::1"]
    for var in ("NO_PROXY", "no_proxy"):
        have = [h for h in os.environ.get(var, "").split(",") if h.strip()]
        os.environ[var] = ",".join(have + [h for h in keep if h not in have])


def main(argv=None):
    bypass_proxy_for_loopback()
    a = build_parser().parse_args(argv)
    return {
        "wire": cmd_wire,
        "agent": cmd_agent,
        "units": cmd_units,
        "env": cmd_env,
        "routes": cmd_routes,
        "omni": cmd_omni,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
