"""``ab --device m3`` (abm3): the helper-Mac lane of the correctness stages. Pure parts only: the real run is the M3 A/B proof."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from yunshu_verify import paths as _vpaths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from tests.support.timing import wall_clock
from tests.support.verify_ab_support import repo  # noqa: E402,F401,F811  (the shared ab repo fixture)
from yunshu_verify import abm3, cli_ab, cli_parser  # noqa: E402

ENTRY = {"id": "tiny-qwen35", "dir": "tiny/qwen35", "devices": ["m3", "m5"]}
ARM = lambda name, **k: SimpleNamespace(
    name=name, python=k.get("python"), dirty=k.get("dirty", False)
)  # noqa: E731


def args(**k):
    return SimpleNamespace(engaged=k.get("engaged"), models_dir=None)


def test_only_correctness_stages_of_an_allowlisted_model_run_on_the_helper(monkeypatch):
    from yunshu_verify import m3

    monkeypatch.setattr(m3, "preflight", lambda entry, d: Path("/x"))
    ok = abm3.refusal(
        ENTRY, ["smoke", "identity", "apc"], args(), ARM("base"), ARM("cand")
    )
    assert ok is None
    assert "timing, memory or device-numerics" in abm3.refusal(
        ENTRY, ["smoke", "speed"], args(), ARM("base"), ARM("cand")
    )
    assert "allowlist" in abm3.refusal(
        {**ENTRY, "devices": ["m5"]}, ["smoke"], args(), ARM("base"), ARM("cand")
    )
    assert "--engaged" in abm3.refusal(
        ENTRY, ["smoke"], args(engaged=["log:x"]), ARM("base"), ARM("cand")
    )
    assert "own interpreter" in abm3.refusal(
        ENTRY, ["smoke"], args(), ARM("base", python="/v/bin/python"), ARM("cand")
    )
    assert "uncommitted" in abm3.refusal(
        ENTRY, ["smoke"], args(), ARM("base"), ARM("cand", dirty=True)
    )


def test_preflight_problems_are_a_refusal_not_a_late_failure(monkeypatch):
    from yunshu_verify import m3

    def boom(entry, d):
        raise ValueError("checkpoint not available to sync")

    monkeypatch.setattr(m3, "preflight", boom)
    assert (
        abm3.refusal(ENTRY, ["smoke"], args(), ARM("base"), ARM("cand"))
        == "checkpoint not available to sync"
    )


def test_the_remote_spec_names_no_machine_path_and_maps_each_arm_to_its_own_tree():
    spec = {
        "run_id": "r", "model_dir": f"{_vpaths.MODELS_PRIMARY}/tiny/qwen35", "capture_dir": "/Volumes/P5Plus/x/cap", "log_dir": "/Volumes/P5Plus/x/logs",
        "arms": [{"name": "base", "tree": "/b", "python": None}, {"name": "cand", "tree": "/c", "python": None}, {"name": "candoff", "tree": "/c", "python": None}],
    }  # fmt: skip
    out = abm3.remote_spec(spec, ENTRY)
    assert "/Volumes" not in json.dumps(out)
    assert [a["tree"] for a in out["arms"]] == [
        "${M3_TREE_BASE}",
        "${M3_TREE_CAND}",
        "${M3_TREE_CAND}",
    ]
    # the input is untouched
    assert (
        out["model_dir"] == "${M3_MODELS}/tiny/qwen35"
        and spec["arms"][0]["tree"] == "/b"
    )


def test_placeholders_expand_from_the_helper_environment_and_an_unset_one_is_an_error(
    monkeypatch,
):
    monkeypatch.setenv("M3_TREE_BASE", "/h/wt-BASE")
    assert abm3.expand_env({"a": ["${M3_TREE_BASE}/python", 3], "b": {"c": "x"}}) == {
        "a": ["/h/wt-BASE/python", 3],
        "b": {"c": "x"},
    }
    monkeypatch.delenv("M3_TREE_CAND", raising=False)
    with pytest.raises(KeyError, match="M3_TREE_CAND"):
        abm3.expand_env("${M3_TREE_CAND}")


def test_capture_files_travel_back_as_events(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "base.smoke.json").write_text('{"d": 1}')
    (tmp_path / "sub" / "cand.x.json").write_text('{"d": 2}')
    evs = abm3.capture_events(tmp_path)
    assert [(e["name"], e["text"]) for e in evs] == [
        ("base.smoke.json", '{"d": 1}'),
        ("sub/cand.x.json", '{"d": 2}'),
    ]
    assert abm3.capture_events(tmp_path / "missing") == []


def test_the_m3run_command_carries_three_trees_the_checkpoint_and_the_spec(
    tmp_path, monkeypatch
):
    from yunshu_verify import session

    monkeypatch.setattr(
        session, "resolve_model_dir", lambda entry, dirs: Path("/models/tiny/qwen35")
    )
    cmd = abm3.command(
        ENTRY, "b" * 40, "c" * 40, tmp_path / "m3spec-k", "spec.json", None
    )
    assert cmd[0].endswith("scripts/dev/m3run")
    assert (
        cmd[cmd.index("BASE=" + "b" * 40) - 1] == "--also-tree"
        and cmd[cmd.index("CAND=" + "c" * 40) - 1] == "--also-tree"
    )
    assert cmd[cmd.index("--model-at") : cmd.index("--model-at") + 3] == [
        "--model-at",
        "tiny/qwen35",
        "/models/tiny/qwen35",
    ]
    assert (
        "--spec-m3" in cmd
        and cmd[cmd.index("--spec-m3") + 1] == "ab-spec/m3spec-k/spec.json"
        and "--stdout-events" in cmd
        and "--expand-env" in cmd
    )
    # m3run quotes the command: the helper's variables cannot appear in it
    assert not any("$" in c for c in cmd)


def test_run_writes_the_events_and_the_capture_files_a_queue_job_would_have(
    tmp_path, monkeypatch
):
    from yunshu_verify import session

    monkeypatch.setattr(
        session, "resolve_model_dir", lambda entry, dirs: Path("/models/tiny/qwen35")
    )
    lines = [
        "m3run: running (job 1)\n",
        'VERIFY-EVENT {"t": "cell", "cell_id": "ab_smoke", "status": "PASS", "variant": "base"}\n',
        'VERIFY-EVENT {"t": "capture_file", "name": "base.smoke.json", "text": "{\\"d\\": 1}"}\n',
        'VERIFY-EVENT {"t": "complete", "complete": true, "run_id": "r"}\n',
    ]

    class Proc:
        stdout = io.StringIO("".join(lines))

        def wait(self):
            return 0

    seen = {}

    def popen(cmd, **kw):
        seen["cwd"] = kw["cwd"]
        return Proc()

    spec = {
        "run_id": "r",
        "model_dir": "/m",
        "capture_dir": "/c",
        "log_dir": "/l",
        "arms": [{"name": "base", "tree": "/b"}, {"name": "cand", "tree": "/c"}],
    }
    events, caps = tmp_path / "e.jsonl", tmp_path / "caps"
    complete, rc, _ = abm3.run(
        ENTRY,
        spec,
        "b" * 40,
        "c" * 40,
        tmp_path,
        events,
        caps,
        tmp_path,
        None,
        "k",
        log=lambda m: None,
        popen=popen,
    )
    assert complete and rc == 0 and seen["cwd"] == str(tmp_path)
    # capture events are files, not event lines
    assert [json.loads(x)["t"] for x in events.read_text().splitlines()] == [
        "cell",
        "complete",
    ]
    assert (caps / "base.smoke.json").read_text() == '{"d": 1}'
    assert (
        json.loads((tmp_path / "m3spec-k" / "spec.json").read_text())["arms"][0]["tree"]
        == "${M3_TREE_BASE}"
    )


def test_an_unfinished_worker_is_not_complete(tmp_path, monkeypatch):
    from yunshu_verify import session

    monkeypatch.setattr(session, "resolve_model_dir", lambda entry, dirs: Path("/m"))

    class Proc:
        stdout = io.StringIO(
            'VERIFY-EVENT {"t": "cell", "cell_id": "c", "status": "PASS", "variant": "v"}\n'
        )

        def wait(self):
            return 1

    complete, rc, _ = abm3.run(
        ENTRY,
        {"arms": []},
        "b" * 9,
        "c" * 9,
        tmp_path,
        tmp_path / "e",
        tmp_path / "c",
        None,
        None,
        "k",
        log=lambda m: None,
        popen=lambda *a, **k: Proc(),
    )
    assert not complete and rc == 1


def test_ab_worker_prints_events_and_captures_when_asked(tmp_path, monkeypatch, capsys):
    from yunshu_verify import abrun

    cap = tmp_path / "cap"
    spec = {"run_id": "r", "capture_dir": "${TMPDIR}/ab-cap", "arms": []}
    (tmp_path / "ab-spec").mkdir()
    (tmp_path / "ab-spec" / "spec.json").write_text(json.dumps(spec))
    monkeypatch.setenv("M3_MODELS", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))

    def fake_worker(s, emit):
        Path(s["capture_dir"]).mkdir(parents=True)
        (Path(s["capture_dir"]) / "base.x.json").write_text("{}")
        emit({"t": "cell", "cell_id": "ab_smoke", "variant": "base", "status": "PASS"})

    monkeypatch.setattr(abrun, "worker", fake_worker)
    rc = cli_ab.cmd_ab_worker(
        SimpleNamespace(
            spec=None,
            spec_m3="ab-spec/spec.json",
            events=None,
            stdout_events=True,
            expand_env=True,
        )
    )
    out = capsys.readouterr().out
    got = [
        json.loads(x[len("VERIFY-EVENT ") :])
        for x in out.splitlines()
        if x.startswith("VERIFY-EVENT ")
    ]
    assert (
        rc == 0
        and [e["t"] for e in got] == ["cell", "capture_file", "complete"]
        and got[1]["name"] == "base.x.json"
    )
    assert cap.exists() is False


def test_ab_worker_needs_somewhere_to_put_its_events(capsys):
    assert (
        cli_ab.cmd_ab_worker(
            SimpleNamespace(
                spec="x",
                spec_m3=None,
                events=None,
                stdout_events=False,
                expand_env=False,
            )
        )
        == 2
    )


def test_ab_takes_a_device_flag_and_a_tiny_correctness_suite():
    from yunshu_verify import ab

    assert ab.parse_suite("tiny-correctness")[1] == ["smoke", "identity", "apc"]
    assert set(ab.parse_suite("tiny-correctness")[1]) <= abm3.STAGES_ON_M3
    with pytest.raises(SystemExit):  # an unknown device is an argparse error
        cli_parser.main(
            [
                "--parse-only",
                "ab",
                "--base",
                "a",
                "--cand",
                "b",
                "--model",
                "m",
                "--label",
                "l",
                "--device",
                "m4",
            ]
        )
    assert (
        cli_parser.main(
            [
                "--parse-only",
                "ab",
                "--base",
                "a",
                "--cand",
                "b",
                "--model",
                "m",
                "--label",
                "l",
                "--device",
                "m3",
            ]
        )
        == 0
    )


@wall_clock
def test_m3run_refuses_a_bad_also_tree_before_it_touches_the_helper():
    def run(spec):
        return subprocess.run(
            [str(ROOT / "scripts/dev/m3run"), "--also-tree", spec, "--", "true"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            # a fake remote: a hold on the real helper does not answer for it, and nothing can reach it
            env={**os.environ, "M3RUN_SSH": "/usr/bin/false"},
        )

    for bad in ("lower=HEAD", "NOREF", "BASE=not-a-commit-xyz"):
        r = run(bad)
        assert r.returncode == 2 and "m3run: --also-tree" in r.stderr, (bad, r.stderr)


def test_the_helper_lane_produces_the_same_verdict_as_the_queue_lane(
    tmp_path, repo, monkeypatch
):  # noqa: F811
    """Same A/B, same scripted arm results: ``--device m3`` and the queue lane agree on every stage; only the device and the GPU minutes differ."""
    import copy

    from tests.support.verify_ab_support import BASE_SCRIPT, FakeGq, run_ab

    suite = "smoke,identity,apc"
    code5, v5, _, _ = run_ab(
        tmp_path / "m5", repo, monkeypatch, BASE_SCRIPT, suite=suite
    )
    (tmp_path / "m5").mkdir(exist_ok=True)
    played: list[str] = []

    def fake_run(
        entry,
        spec,
        base_commit,
        cand_commit,
        work_dir,
        events,
        capture_dir,
        tree,
        models_dir,
        tag,
        log=print,
        popen=None,
    ):
        spec_file = work_dir / f"{tag}.spec.json"
        spec_file.write_text(json.dumps(spec))
        FakeGq(BASE_SCRIPT).submit(
            "m3", ["ab-worker", "--spec", str(spec_file)], out=events
        )
        played.append(tag)
        return True, 0, 1.0

    monkeypatch.setattr(abm3, "refusal", lambda *a, **k: None)
    monkeypatch.setattr(abm3, "run", fake_run)
    code3, v3, gq3, _ = run_ab(
        tmp_path / "m3", repo, monkeypatch, BASE_SCRIPT, suite=suite, device="m3"
    )
    assert played and gq3.submits == [], "the helper lane must not queue a gpuq job"
    assert v3["device"] == "m3" and v5["device"] == "m5" and v3["gpu_minutes"] == 0
    assert code3 == code5 and v3["overall"] == v5["overall"]
    strip = lambda v: [
        {k: x for k, x in st.items() if k not in ("wall_s", "seconds", "jobs")}
        for st in copy.deepcopy(v["stages"])
    ]  # noqa: E731
    assert [(st["name"], st["status"]) for st in strip(v3)] == [
        (st["name"], st["status"]) for st in strip(v5)
    ]


def test_ab_device_defaults_to_auto_and_auto_falls_back_to_the_m5_queue(monkeypatch):
    """Proven 11-29 on tiny-qwen35 (fv2-m3proof-*): the PASS pair and the identity-FAIL pair give the same verdicts on the M3 and the M5, so `auto` is the default."""
    from yunshu_verify import cli, interpreter

    seen = []
    monkeypatch.setattr(cli, "cmd_ab", lambda a: seen.append(a.device) or 0)
    monkeypatch.setattr(interpreter, "require", lambda c: 0)
    base = ["ab", "--base", "a", "--cand", "b", "--model", "m", "--label", "l"]
    for extra in ([], ["--device", "m5"], ["--device", "m3"]):
        assert cli_parser.main([*base, *extra]) == 0
    assert seen == ["auto", "m5", "m3"]


def test_auto_runs_on_the_queue_when_the_helper_refuses(tmp_path, repo, monkeypatch):  # noqa: F811
    from tests.support.verify_ab_support import BASE_SCRIPT, run_ab

    monkeypatch.setattr(abm3, "refusal", lambda *a, **k: "stage speed needs the M5")
    code, v, gq, _ = run_ab(
        tmp_path,
        repo,
        monkeypatch,
        BASE_SCRIPT,
        suite="smoke,identity,apc",
        device="auto",
    )
    assert v["device"] == "m5" and gq.submits, (
        "auto must use the gpuq lane when the helper lane is refused"
    )
