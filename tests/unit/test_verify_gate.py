"""yunshu-verify gate: the pure judges (fail closed), the long-suite reference, the evidence fingerprint and the job port.

Ported from the deleted test_yv_verify.py gate groups (judge_rows, judge_long, long_base) and test_yv_free_port.py. The gate's
own run (resume, install marker, reuse) needs a fake queue and a gate script; those paths are covered by test_verify_ab.py.
The server_path judge is a release-gate script (scripts/release/check_server_path.py), which survives the yv deletion.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import gate  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "f.txt").write_text("one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "one")
    return repo


def _commit(repo: Path, text: str) -> None:
    (repo / "f.txt").write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", text)


# -- stage rows -------------------------------------------------------------------------------------------------------------
def test_judge_rows():
    ok, why = gate.judge_rows(
        [
            {"check": "install.build", "status": "PASS"},
            {"check": "install.x", "status": "SKIP", "optional": True},
        ],
        "install.",
    )
    assert ok and not why
    ok, why = gate.judge_rows(
        [
            {"check": "install.build", "status": "PASS"},
            {"check": "families.gemma", "status": "SKIP"},
        ],
        "",
    )
    assert not ok and "families.gemma" in why[0]
    ok, _ = gate.judge_rows(
        [{"check": "serve-27b.server_path", "status": "CONTENDED", "detail": "x"}],
        "serve-27b.",
    )
    assert not ok
    assert not gate.judge_rows([], "soak.")[0]  # no rows: the stage did not finish
    assert not gate.judge_rows([{"check": "soak.boot", "status": "SKIP"}], "soak.")[0]
    # a stage judges only its own rows
    ok, _ = gate.judge_rows(
        [
            {"check": "soak.mmlu", "status": "PASS"},
            {"check": "soak.realistic", "status": "FAIL"},
        ],
        "soak.mmlu",
    )
    assert ok


# -- long suite -------------------------------------------------------------------------------------------------------------
def test_long_base_is_the_newest_release_tag_before_head(tmp_path):
    repo = _repo(tmp_path)
    assert gate.long_base(repo) == "origin/main"  # no tag reachable
    _git(repo, "tag", "v0.0.1")
    _commit(repo, "two\n")
    assert gate.long_base(repo) == "v0.0.1"
    _git(repo, "tag", "v0.0.2")  # HEAD is the release under test: the tag before it
    assert gate.long_base(repo) == "v0.0.1"


def test_long_base_skips_a_tag_that_predates_the_mlx_pin(tmp_path, monkeypatch):
    from yunshu_verify import mlxpin

    repo = _repo(tmp_path)
    _git(repo, "tag", "v0.0.1")  # an old release before the pin
    _commit(repo, "pin\n")
    pin = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(mlxpin, "PIN_MERGE", pin)
    _commit(repo, "head\n")
    assert (
        gate.long_base(repo) == pin
    )  # v0.0.1 cannot run its kernels on the pinned MLX
    _git(repo, "tag", "v0.0.2", pin)
    _commit(repo, "head2\n")
    assert (
        gate.long_base(repo) == "v0.0.2"
    )  # a release at or after the pin is used as is


# -- evidence fingerprint ---------------------------------------------------------------------------------------------------
def test_stage_fingerprint_reruns_on_any_change_and_reuses_the_same_tree(tmp_path):
    repo = _repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    base = gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo)
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo) == base
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "9"}, head, repo) != base
    assert gate.stage_fingerprint("serve-27b", {"AGENT_TURNS": "4"}, head, repo) != base
    (repo / "f.txt").write_text("uncommitted\n")  # an uncommitted edit reruns
    edited = gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo)
    assert edited != base
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo) == edited
    _git(repo, "checkout", "--", "f.txt")
    assert gate.stage_fingerprint("install", {"AGENT_TURNS": "4"}, head, repo) == base


# -- job ports --------------------------------------------------------------------------------------------------------------
def test_gate_job_port_is_free_at_submit_time():
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    held.listen(1)
    port = held.getsockname()[1]
    try:
        with pytest.raises(RuntimeError):
            gate._free_port(first=port, last=port)
    finally:
        held.close()


def test_no_fixed_gate_port_left():
    assert not hasattr(gate, "GATE_PORT")


# -- server_path judge (release gate script, not yv) ------------------------------------------------------------------------
def _load_server_path():
    spec = importlib.util.spec_from_file_location(
        "check_server_path", ROOT / "scripts/release/check_server_path.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_server_path_judge_noise_vs_real_gap():
    m = _load_server_path()
    # one noisy case at 0.947 (a former flake) with a mean of 1.0 passes
    assert m.judge([0.987, 1.0, 0.995, 0.947], True, True, 0.90, 0.965) == "PASS"
    # a real 5% serving overhead on every case fails on the geometric mean
    assert m.judge([0.95, 0.95, 0.95, 0.95], True, True, 0.90, 0.965) == "FAIL"
    # one gross regression fails on the floor
    assert m.judge([1.0, 1.0, 1.0, 0.85], True, True, 0.90, 0.965) == "FAIL"
    assert (
        m.judge([1.0], False, True, 0.90, 0.965) == "FAIL"
    )  # text mismatch always fails
    assert (
        m.judge([1.0], True, False, 0.90, 0.965) == "FAIL"
    )  # spec mismatch always fails
    assert m.judge([], True, True, 0.90, 0.965) == "ERROR"


def test_server_path_sane_text_check():
    m = _load_server_path()
    ref = "Here is a Least Recently Used (LRU) Cache implementation.\n" * 4
    assert m.texts_sane([ref[:-10] + "different!", ref.replace("Cache", "cache")], ref)
    assert not m.texts_sane([""], ref)  # empty stream
    assert not m.texts_sane([ref[:20]], ref)  # truncated
    assert not m.texts_sane(["garbage " * 30], ref)  # different opening
    assert not m.texts_sane([ref], "")


def test_gate_install_root_is_external_and_infra_is_exit_2(monkeypatch, capsys):
    import types

    from yunshu_verify import cli, gate
    from yunshu_verify.gpuq import InfraError

    assert not str(gate.default_root().parent / "gate-root").startswith(
        str(__import__("pathlib").Path.home())
    )
    monkeypatch.setattr(
        gate,
        "run_gate",
        lambda *a, **k: (_ for _ in ()).throw(InfraError("queue down")),
    )
    ns = types.SimpleNamespace(
        stages="install",
        fresh=False,
        priority=0,
        ref=None,
        label_prefix=None,
        root=None,
        cell_timeout_min=None,
        waive=[],
        waived_by="",
    )
    assert (
        cli.cmd_gate(ns) == 2 and "infra error: queue down" in capsys.readouterr().out
    )


def test_record_replay_measure_without_a_second_resident_model(tmp_path, monkeypatch):
    """Flash-Next (77 GB) measures the reference side alone (--record) and the server alone (--replay):
    replay loads no engine and no stock server, and judges from the file."""
    import argparse
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts/research"))
    sys.path.insert(0, str(ROOT / "scripts/release"))
    import probe_server_path

    calls = []

    def fake_http(url, model, msgs, max_tokens):
        calls.append(url)
        return {
            "decode_tps": 98.0,
            "text": "Hello there, this is the same opening text.",
        }

    monkeypatch.setattr(probe_server_path, "run_http", fake_http)
    m = _load_server_path()
    rec = tmp_path / "inproc.json"
    rec.write_text(
        json.dumps(
            {
                "spec_kind": "mtp",
                "cases": {
                    "code@0": {
                        "warm_text": "Hello there, this is the same opening text.",
                        "rates": [100.0] * 3,
                        "texts": ["Hello there, this is the same opening text."] * 3,
                    }
                },
            }
        )
    )
    a = argparse.Namespace(
        replay=rec,
        record=None,
        model="m",
        url="http://x",
        served_name="n",
        tasks=["code"],
        contexts=[0],
        max_tokens=8,
        repeats=3,
        server_log=None,
        text_check="exact",
        min_ratio=0.9,
        min_geomean=0.965,
    )
    out = m.measure(a)
    assert out["status"] == "PASS" and out["cases"][0]["ratio"] == 0.98
    assert len(calls) == 4  # one warm-up + three reps; no engine was constructed


def test_stock_speed_record_then_replay(tmp_path, monkeypatch):
    import argparse
    import importlib.util
    import json
    import sys

    sys.path.insert(0, str(ROOT / "scripts/research"))
    sys.path.insert(0, str(ROOT / "scripts/release"))
    import probe_server_path

    spec = importlib.util.spec_from_file_location(
        "check_stock_speed", ROOT / "scripts/release/check_stock_speed.py"
    )
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    monkeypatch.setattr(
        probe_server_path,
        "run_http",
        lambda url, model, msgs, n: {
            "decode_tps": 100.0 if "stock" in url else 98.0,
            "text": "t",
        },
    )
    started = []
    monkeypatch.setattr(
        st,
        "start_stock",
        lambda *a, **k: (
            started.append(1) or type("P", (), {"poll": lambda s: None, "pid": 1})()
        ),
    )
    monkeypatch.setattr(st, "wait_ready", lambda *a, **k: None)
    monkeypatch.setattr(st, "stop", lambda p: None)
    monkeypatch.setattr(st, "was_contended", lambda *a: False)
    base = dict(
        stock_port=18999,
        stock_log=tmp_path / "l",
        model="m",
        url="http://yunshu",
        served_name="n",
        tasks=["code"],
        contexts=[0],
        max_tokens=8,
        repeats=3,
        min_ratio=0.9,
        min_geomean=0.97,
        replay=None,
        record=None,
    )
    f = tmp_path / "stock.json"
    monkeypatch.setattr(st, "STOCK_PY", "x")
    # stock is reached at http://127.0.0.1:<port>: tag that url "stock" through the port number
    st_port_url = "http://127.0.0.1:18999"
    monkeypatch.setattr(
        probe_server_path,
        "run_http",
        lambda url, model, msgs, n: {
            "decode_tps": 100.0 if url == st_port_url else 98.0,
            "text": "t",
        },
    )
    rec = st.measure(argparse.Namespace(**{**base, "record": f}))
    assert (
        rec["status"] == "PASS"
        and json.loads(f.read_text())["cases"]["code@0"]["tps"] == [100.0] * 3
    )
    out = st.measure(argparse.Namespace(**{**base, "replay": f}))
    assert out["status"] == "PASS" and out["cases"][0]["ratio"] == 0.98
    assert len(started) == 1  # the replay phase started no stock server


@pytest.mark.parametrize(
    "rc,passed,verdict",
    [
        (0, True, ""),
        (1, False, "FAIL"),
        (2, False, "INCONCLUSIVE"),
        (3, False, "PENDING"),
    ],
)
def test_long_stage_is_the_quality_gate_and_only_pass_passes(
    monkeypatch, tmp_path, rc, passed, verdict
):
    from yunshu_verify import gate, quality

    seen = []

    def run(ns):
        seen.append(ns)
        print("the quality table")
        return rc

    monkeypatch.setattr(quality, "run", run)
    ok, why, where = gate.run_long_stage(
        {"base": "v1", "model": "m", "cand": "c" * 40}, lambda _: None, tmp_path, 3
    )
    assert ok is passed
    assert (seen[0].base, seen[0].cand, seen[0].priority) == ("v1", "c" * 40, 3)
    assert not (seen[0].no_wait or seen[0].calibrate or seen[0].paths)
    assert (why == []) if passed else why[0] == f"quality {verdict}"
    report = Path(where).read_text()
    assert "the quality table" in report and gate.LONG_NOT_COVERED in report


def test_long_stage_infra_error_fails(monkeypatch, tmp_path):
    from yunshu_verify import gate, quality
    from yunshu_verify.gpuq import InfraError

    def run(ns):
        raise InfraError("queue gone")

    monkeypatch.setattr(quality, "run", run)
    ok, why, _ = gate.run_long_stage(
        {"base": "v1", "model": "m", "cand": "c" * 40}, lambda _: None, tmp_path, 0
    )
    assert not ok and "queue gone" in why[-1]


def test_long_gate_fresh_and_failed_stage_rerun(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(gate, "git", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(gate, "stage_fingerprint", lambda *a: "same")
    monkeypatch.setattr(gate, "local_env", lambda: {})
    calls = []

    def run_long(*args):
        calls.append(1)
        return (len(calls) > 1, ["INFRA_ERROR"] if len(calls) == 1 else [], "ab")

    monkeypatch.setattr(gate, "run_long_stage", run_long)
    options = dict(
        stages=["long"],
        gq=SimpleNamespace(),
        runs=tmp_path,
        repo=tmp_path,
        extra_env={"M": str(tmp_path), "GATE_LONG_BASE": "base"},
        log=lambda _: None,
    )
    assert gate.run_gate(**options) != 0  # failed/infra is not reused
    assert gate.run_gate(**options) == 0
    assert gate.run_gate(**options) == 0 and len(calls) == 2  # PASS reused normally
    assert gate.run_gate(**options, resume=False) == 0 and len(calls) == 3


def _gate_opts(monkeypatch, tmp_path, long_ok, blocks_ok):
    from types import SimpleNamespace

    from yunshu_verify import blocksrun, gate

    calls = []
    monkeypatch.setattr(gate, "git", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(gate, "stage_fingerprint", lambda *a: "same")
    monkeypatch.setattr(gate, "local_env", lambda: {})

    def run_long(*a):
        calls.append("long")
        return long_ok(), [], "q"

    def run_blocks(*a, **k):
        calls.append("blocks")
        return blocks_ok, [], "b"

    monkeypatch.setattr(gate, "run_long_stage", run_long)
    monkeypatch.setattr(blocksrun, "run", run_blocks)
    opts = dict(
        stages=["long", "blocks"],
        gq=SimpleNamespace(),
        runs=tmp_path,
        repo=tmp_path,
        extra_env={"M": str(tmp_path), "GATE_LONG_BASE": "base"},
        log=lambda _: None,
    )
    return gate, opts, calls


def _verdict(tmp_path):
    return json.loads(next(tmp_path.glob("gate-*/verdict.json")).read_text())


def test_a_failed_stage_does_not_stop_the_later_ones_and_resume_reruns_only_it(
    monkeypatch, tmp_path
):
    state = {"ok": False}
    gate, opts, calls = _gate_opts(monkeypatch, tmp_path, lambda: state["ok"], True)
    assert gate.run_gate(**opts) == 1
    assert calls == ["long", "blocks"]
    assert _verdict(tmp_path)["failed"] == ["long"]
    assert gate.LONG_NOT_COVERED in next(tmp_path.glob("gate-*/verdict.md")).read_text()
    state["ok"] = True
    assert gate.run_gate(**opts) == 0
    assert calls == ["long", "blocks", "long"]


def test_a_waiver_is_signed_recorded_and_listed(monkeypatch, tmp_path):
    from yunshu_verify.gpuq import InfraError

    gate, opts, calls = _gate_opts(monkeypatch, tmp_path, lambda: False, True)
    for bad in ({"waive": {"long": "x"}}, {"waive": {"long": " "}, "waived_by": "me"}):
        with pytest.raises(InfraError):
            gate.run_gate(**opts, **bad)
    with pytest.raises(InfraError):
        gate.run_gate(**opts, waive={"install": "x"}, waived_by="me")
    assert not calls
    assert (
        gate.run_gate(**opts, waive={"long": "no calibration"}, waived_by="lead") == 0
    )
    assert calls == ["blocks"]
    v = _verdict(tmp_path)
    assert v["waived"] == [
        {"name": "long", "status": "WAIVED", "reason": "no calibration", "by": "lead"}
    ]
    assert gate.run_gate(**opts) == 0 and calls == ["blocks"]  # kept for this commit
    assert gate.run_gate(**opts, resume=False) == 1  # --fresh drops it


def test_stages_never_run_on_another_commits_install(monkeypatch, tmp_path):
    """Run 1: install fails and families must not test the old tools. Run 2: install passes and families runs."""
    from types import SimpleNamespace

    from yunshu_verify import gate

    monkeypatch.setattr(gate, "git", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(gate, "stage_fingerprint", lambda *a: "same")
    monkeypatch.setattr(gate, "local_env", lambda: {})
    monkeypatch.setattr(gate, "_free_port", lambda: 18990)
    root = tmp_path / "root"
    root.mkdir()
    (root / ".verify-install-commit").write_text(
        "b" * 40
    )  # an earlier commit's install
    state = {"install_ok": False}
    ran = []

    class Queue:
        def submit(self, label, argv, **kw):
            env = dict(x.split("=", 1) for x in argv[1:] if "=" in x)
            stage = env["STAGE"]
            ran.append(stage)
            ok = stage != "install" or state["install_ok"]
            row = {
                "check": gate.GATE_STAGES[stage][0] + "x",
                "status": "PASS" if ok else "FAIL",
            }
            out = Path(env["OUT"])
            (out / "results-1.jsonl").write_text(json.dumps(row) + "\n")
            return stage

        def wait(self, jid):
            return SimpleNamespace(state="done", rc=0)

    opts = dict(
        stages=["install", "families"],
        gq=Queue(),
        runs=tmp_path / "runs",
        repo=tmp_path,
        extra_env={"GATE_ROOT": str(root)},
        log=lambda _: None,
    )
    assert gate.run_gate(**opts) == 1
    assert ran == ["install"]
    verdict = json.loads(
        next((tmp_path / "runs").glob("gate-*/verdict.json")).read_text()
    )
    assert verdict["failed"] == ["install", "families"]
    assert [s["status"] for s in verdict["stages"]] == ["FAIL", "NOT_RUN"]
    state["install_ok"] = True
    assert gate.run_gate(**opts) == 0
    assert ran == ["install", "install", "families"]
    ran.clear()
    (root / ".verify-install-commit").write_text("b" * 40)
    assert gate.run_gate(**opts, waive={"install": "x"}, waived_by="me") == 1
    assert ran == []
