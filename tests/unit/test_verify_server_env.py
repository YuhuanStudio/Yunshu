"""What a measured server gets from the process that starts it: nothing that changes its arithmetic (12-25: a teacher's MLX_ENABLE_TF32=0 did)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from yunshu_cli import service
from yunshu_verify import hermetic, quality
from yunshu_verify.target import Server

ROOT = Path(__file__).resolve().parents[2]
LEAKS = {
    "MLX_ENABLE_TF32": "0",
    "MLX_METAL_FAST_SYNCH": "1",
    "METAL_DEVICE_WRAPPER_TYPE": "1",
    "AGX_RELAX_CDM_CTXSTORE_TIMEOUT": "0",
    "YUNSHU_QSA_SPARSE_PREFILL": "0",
    "SOMETHING_ELSE": "1",
}


def _seen(tmp_path, **kw) -> dict:
    """The environment a server process really has."""
    f = tmp_path / "env.json"
    code = f"import json, os; open({str(f)!r}, 'w').write(json.dumps(dict(os.environ)))"
    srv = Server(
        tmp_path, {}, tmp_path / "log", argv=[sys.executable, "-c", code], **kw
    )
    srv.proc.wait(30)
    for _ in range(100):
        if f.is_file():
            break
        time.sleep(0.05)
    return json.loads(f.read_text())


def test_a_switch_of_the_parent_does_not_reach_the_server(tmp_path, monkeypatch):
    for k, v in LEAKS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("GPUQ_JOB_ID", "j")
    got = _seen(tmp_path)
    assert not set(LEAKS) & set(got)
    assert got["GPUQ_JOB_ID"] == "j"  # gpuq finds a job's leftovers by it
    assert got["PATH"] == service.launch_env()["PATH"]
    assert got["HOME"] != os.environ["HOME"]


def test_the_state_folder_of_the_shell_is_never_the_measured_servers(tmp_path, monkeypatch):  # fmt: skip
    """H133 K1: with YUNSHU_HOME set in the shell the server read the user's settings and wrote into the user's folder."""
    monkeypatch.setenv("YUNSHU_HOME", str(tmp_path / "production"))
    got = _seen(tmp_path)
    assert "YUNSHU_HOME" not in got
    assert got["HOME"] not in (os.environ["HOME"], str(tmp_path / "production"))
    assert "YUNSHU_HOME" in service.launch_env()  # the installed service still gets it


def test_what_an_arm_asks_for_does_reach_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MLX_ENABLE_TF32", "1")
    got = _seen(tmp_path, proc_env={"MLX_ENABLE_TF32": "0"})
    assert got["MLX_ENABLE_TF32"] == "0"


def test_the_measured_server_starts_like_the_installed_one(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_ENDPOINT", "http://mirror")
    plist = service.build_plist(["yunshu"])["EnvironmentVariables"]
    env = hermetic.server_env(str(tmp_path / "home"))
    assert {k: env[k] for k in plist if k != "HF_HUB_OFFLINE"} == {
        k: v for k, v in plist.items() if k != "HF_HUB_OFFLINE"
    }


def test_planning_a_capture_sets_no_switch_in_the_tool_itself():
    """gpuq hands the submitter's environment to the job."""
    code = """
import os, sys
sys.path[:0] = ["python", "scripts"]
before = dict(os.environ)
from types import SimpleNamespace
from pathlib import Path
from yunshu_verify import cli, quality, quality_hand, quality_short, quality_teacher, quality_texts, refcache
from kldcap import qhand, qjudge, qlong, qplan, qrule, qrun, qshort
refcache.runtime_id = lambda p: "r"
ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0, plan_sha="p")
for suite in ("main", "short", "texts"):
    quality_teacher.root(ctx, suite)
new = {k: v for k, v in os.environ.items() if before.get(k) != v}
print([k for k in new if k.startswith(("MLX_", "METAL_", "MTL_", "AGX_", "YUNSHU_"))])
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0 and r.stdout.strip() == "[]", (r.stdout, r.stderr[-800:])


def test_a_switch_the_installed_server_gets_is_in_the_fingerprint(monkeypatch):
    class Arm:
        key, python = "abc", None

    ctx = quality.Ctx(Path("/m/x"), "ident", "corpus", None, 1.0)
    spec = quality.ArmSpec("n", Arm(), "base", {})
    before = spec.key(ctx)
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    assert spec.key(ctx) == before  # it does not reach the server
    given = service.launch_env() | {"MLX_ENABLE_TF32": "0"}
    monkeypatch.setattr(service, "launch_env", lambda: given)
    assert spec.key(ctx) != before
