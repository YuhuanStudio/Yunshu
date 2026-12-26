"""CPU tests for `yunshu-verify m3sweep` (python/yunshu_verify/m3sweep.py): the plan is the retired sweep's, the lane
(m3run + worker) is fail-closed, and every key's record is judged. No helper, no GPU: the lane is faked."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness
from yunshu_verify import paths as _vpaths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
use_harness()

from yunshu_verify import m3sweep as m  # noqa: E402

# The argv of each key's job as the retired scripts/dev/m3sweep built it, on the checkpoints that stay (B-577) (its dry-run plan, before deletion):
# the kind and arguments after the script, with the --out path removed. Local checkpoint paths.
GOLDEN = {
    "env": "env --sync",
    "wire-q25-3b": f"wire --model {_vpaths.MODELS_PRIMARY}/mlx-community/gemma-4-e4b-it-4bit",
    "wire-q35-08b": f"wire --model {_vpaths.MODELS_PRIMARY}/Qwen3.5-0.8B-MLX-bf16",
    "wire-q35-9b": f"wire --model {_vpaths.MODELS_PRIMARY}/Qwen3.5-9B-MLX-4bit",
    "routes": f"routes --model {_vpaths.MODELS_PRIMARY}/Qwen3.5-0.8B-MLX-bf16 --model {_vpaths.MODELS_PRIMARY}/mlx-community/Llama-3.1-8B-Instruct-4bit --multi {_vpaths.MODELS_PRIMARY}/Qwen3.5-0.8B-MLX-bf16 --multi {_vpaths.MODELS_PRIMARY}/mlx-community/Llama-3.1-8B-Instruct-4bit",
    "omni-gemma": f"omni --mode small --model {_vpaths.MODELS_PRIMARY}/gemma-4-e2b-it-4bit --tts {_vpaths.MODELS_PRIMARY}/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16 --asr {_vpaths.MODELS_PRIMARY}/Qwen3-ASR-1.7B-bf16",
    "routes-speech": f"routes --media tts={_vpaths.MODELS_PRIMARY}/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16 --media asr={_vpaths.MODELS_PRIMARY}/Qwen3-ASR-1.7B-bf16 --media translate={_vpaths.MODELS_PRIMARY}/whisper-large-v3-mlx",
    "routes-ocr": f"routes --media ocr={_vpaths.MODELS_PRIMARY}/GLM-OCR-bf16",
    "routes-image": f"routes --media image={_vpaths.MODELS_PRIMARY}/Z-Image-Turbo-mflux-4bit",
    "routes-embed": f"routes --media embed={_vpaths.MODELS_PRIMARY}/Qwen3-Embedding-0.6B",
    "routes-embed2": f"routes --media embed2={_vpaths.MODELS_PRIMARY}/google/embeddinggemma-2",
    "agent-q35-2b": f"agent --strict --model {_vpaths.MODELS_PRIMARY}/Qwen3.5-9B-MLX-4bit",
    "agent-q25-3b": f"agent --model {_vpaths.MODELS_PRIMARY}/mlx-community/gemma-4-e4b-it-4bit",
    "units": f"units --model {_vpaths.MODELS_PRIMARY}/mlx-community/gemma-4-e4b-it-4bit --model {_vpaths.MODELS_PRIMARY}/Qwen3.5-0.8B-MLX-bf16",
}  # fmt: skip


def _without_out(argv: list[str]) -> str:
    i = argv.index("--out")
    return " ".join(argv[2:i] + argv[i + 2 :])


def test_plan_is_the_retired_sweeps_fourteen_keys_with_the_same_argv():
    assert list(m.PLAN) == list(GOLDEN) and len(GOLDEN) == 14
    for k, want in GOLDEN.items():
        assert _without_out(m.local_argv(k, "<OUT>")) == want, k


def test_every_job_argv_parses_with_the_job_script(tmp_path):
    import m3sweep_jobs as jobs

    for k in m.PLAN:
        argv = m.local_argv(k, str(tmp_path / f"{k}.json"))
        ns = jobs.build_parser().parse_args(argv[2:])
        assert ns.cmd in ("env", "wire", "agent", "units", "routes", "omni"), k
        assert ns.out == str(tmp_path / f"{k}.json")
    assert list(tmp_path.iterdir()) == []  # the plan is pure: nothing written


def test_omni_plan_has_the_job_with_its_memory_declared():
    import m3sweep_jobs as jobs

    ns = jobs.build_parser().parse_args(m.local_argv("omni-gemma", "o.json")[2:])
    assert (
        ns.mode == "small"
        and ns.model.endswith("gemma-4-e2b-it-4bit")
        and len(ns.asr) == 1
    )
    assert m.PLAN["omni-gemma"][2] == 14


def test_routes_key_has_two_models_and_a_multi_server():
    cmd = m.local_argv("routes", "r.json")
    assert cmd.count("--model") == 2 and cmd.count("--multi") == 2


def test_every_checkpoint_is_on_the_helper_allowlist():
    for k in m.PLAN:
        assert m.allowlist_problems(k) == [], k


def test_allowlist_is_the_gpuq_m3_list():
    """The helper's allowlist lives in two places (the retired queue's and this one); they must agree."""
    tree = ast.parse((ROOT / "scripts/dev/gpuq_remote.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == "M3_MODELS" for t in node.targets
        ):
            names = {
                e.value
                for e in ast.walk(node.value)
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            }
            break
    else:
        raise AssertionError("gpuq_remote.M3_MODELS not found")
    assert frozenset(names) == m.M3_MODELS


def test_non_allowlisted_checkpoint_is_refused(monkeypatch):
    monkeypatch.setitem(m.PLAN, "rogue", ("wire", ["Qwen3-Omni-30B-bf16"], 20, 30))
    assert m.allowlist_problems("rogue") == [
        "Qwen3-Omni-30B-bf16: not on the helper allowlist"
    ]


def test_helper_argv_uses_the_synced_basenames(monkeypatch):
    monkeypatch.setenv("M3_MODELS", "/h/.m3-home/models")
    argv = m.helper_argv("routes-embed2", "o.json")
    assert "--media" in argv and "embed2=/h/.m3-home/models/embeddinggemma-2" in argv


def test_m3run_session_is_the_committed_tree_with_its_checkpoints(tmp_path):
    cmd = m.m3run_argv("routes", tmp_path)
    assert cmd[0] == str(tmp_path / "scripts/dev/m3run") and cmd[1] == "--committed"
    assert (
        cmd.count("--model") == 2
    )  # the two checkpoints the job reads (the multi servers use the same two)
    assert cmd[cmd.index("--") + 1 :] == [
        "python",
        "-m",
        "yunshu_verify.m3sweep",
        "worker",
        "--key",
        "routes",
    ]


# -- judgement: every way the lane can go wrong is not green

GOOD = {"complete": True, "pass": True, "device": "m3"}


def _rec(**kw):
    rec = {
        "key": "units",
        "rc": 0,
        "timed_out": False,
        "device": "m3",
        "output": dict(GOOD),
    }
    rec.update(kw)
    return json.dumps(rec)


@pytest.mark.parametrize(
    "rc, records, status",
    [
        (0, [_rec()], "PASS"),  # the control: a clean record is green
        (0, [], "FAIL"),  # no record: the helper run ended without its closing record
        (1, [_rec()], "FAIL"),  # m3run exited nonzero
        (0, [_rec(rc=1)], "FAIL"),  # the job exited nonzero
        (0, [_rec(output=None)], "FAIL"),  # the job wrote no output
        (
            0,
            [_rec(output={"complete": False, "pass": True, "device": "m3"})],
            "FAIL",
        ),  # incomplete evidence
        (
            0,
            [
                _rec(
                    output={
                        "complete": True,
                        "pass": False,
                        "failures": ["x"],
                        "device": "m3",
                    }
                )
            ],
            "FAIL",
        ),
        (0, [_rec(device="m5")], "FAIL"),  # the worker ran on the wrong device
        (0, [_rec(output={"complete": True, "pass": True, "device": "m5"})], "FAIL"),
        (0, [_rec(device=None)], "FAIL"),  # no device stamped: not evidence of the m3
        (124, [], "INFRA"),  # the helper's stall guard killed the session
        (255, [], "INFRA"),  # ssh dropped
        (0, [_rec(timed_out=True, rc=124)], "INFRA"),  # the job's own limit
        (0, ["not json"], "FAIL"),
        (
            0,
            [_rec(), _rec()],
            "FAIL",
        ),  # two records: one job per key, so two is a broken session
    ],
)
def test_judgement_fails_closed(rc, records, status):
    got, problems, _out = m.judge_record(rc, records)
    assert got == status, problems
    assert (got == "PASS") == (problems == [])


def test_judge_output_of_a_real_failure_names_the_failures():
    assert m.judge_output(
        {"complete": True, "pass": False, "failures": ["wire: x"]}
    ) == ["wire: x"]
    assert m.judge_output(None) == ["output missing"]
    assert m.judge_output(GOOD) == []


# -- the lane and the verdict, with fakes


def _fake_lane(monkeypatch, root, fail=(), no_record=(), infra=()):
    """Replace the helper with a fake: each key passes unless named. Returns the sessions it was asked to run."""
    tmp_path = root
    sessions = []

    def run_m3run(cmd, cwd):
        key = cmd[cmd.index("--key") + 1]
        sessions.append((key, cmd))
        if key in no_record:
            return 0, []
        if key in infra:
            return 124, []
        out = dict(GOOD, verified_served_routes=[], known_gaps={})
        if key in fail:
            out["pass"] = False
            out["failures"] = ["boom"]
        return 0, [_rec(key=key, output=out)]

    monkeypatch.setattr(m, "run_m3run", run_m3run)
    monkeypatch.setattr(m, "BUILD", tmp_path / "build")
    monkeypatch.setattr(
        m, "clean_worktree", lambda top, sha, path: str(tmp_path / "tree")
    )
    monkeypatch.setattr(m, "route_coverage", lambda outputs, selected: [])
    monkeypatch.setattr(m, "drop_models", lambda top, names: DROPPED.append(names))
    return sessions


DROPPED: list[list[str]] = []


def test_the_sweep_takes_its_checkpoints_off_the_helper(monkeypatch, tmp_path):
    _fake_lane(monkeypatch, tmp_path)
    DROPPED.clear()
    m.run(only=["units"], results=str(tmp_path / "store"))
    assert DROPPED == [["Qwen3.5-0.8B-MLX-bf16", "gemma-4-e4b-it-4bit"]]


def test_one_session_per_key_and_store_cells(monkeypatch, tmp_path):
    sessions = _fake_lane(monkeypatch, tmp_path, fail=("routes-ocr",), infra=("env",))
    assert m.run(only=["env,routes-ocr,units"], results=str(tmp_path / "store")) == 1
    assert [k for k, _ in sessions] == ["env", "routes-ocr", "units"]
    assert all("--committed" in c for _, c in sessions)
    v = json.loads(next((tmp_path / "build").glob("*/verdict.json")).read_text())
    assert v["verdict"] == "FAIL"  # one FAIL outranks the INFRA of env
    assert (
        v["jobs"]["env"]["status"] == "INFRA"
        and v["jobs"]["routes-ocr"]["status"] == "FAIL"
    )
    assert v["jobs"]["units"]["status"] == "PASS"
    # the store: a run of tier m3, one cell per key
    run_dir = next((tmp_path / "store/runs").iterdir())
    events = [
        json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()
    ]
    runs = [e for e in events if e["t"] == "run"]
    assert runs[-1]["tier"] == "m3" and runs[-1]["verdict"] == "FAIL"
    cells = {e["cell_id"]: e["status"] for e in events if e["t"] == "cell"}
    assert cells == {
        "m3sweep:env": "INFRA",
        "m3sweep:routes-ocr": "FAIL",
        "m3sweep:units": "PASS",
    }


def test_a_green_full_run_is_pass_and_a_missing_record_is_not(monkeypatch, tmp_path):
    green, missing = tmp_path / "green", tmp_path / "missing"
    _fake_lane(monkeypatch, green)
    assert m.run(results=str(green / "store")) == 0
    sessions = _fake_lane(monkeypatch, missing, no_record=("units",))
    assert m.run(results=str(missing / "store")) == 1
    assert len(sessions) == 14  # the whole plan ran; the one without its record is FAIL
    v = json.loads(next((missing / "build").glob("*/verdict.json")).read_text())
    assert v["verdict"] == "FAIL" and v["jobs"]["units"]["status"] == "FAIL"


def test_unknown_key_is_refused_before_anything_runs(monkeypatch, tmp_path):
    sessions = _fake_lane(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        m.run(only=["nope"], results=str(tmp_path / "store"))
    assert sessions == []


def test_a_refused_checkpoint_fails_its_key_without_a_session(monkeypatch, tmp_path):
    sessions = _fake_lane(monkeypatch, tmp_path)
    monkeypatch.setitem(m.PLAN, "rogue", ("wire", ["Qwen3-Omni-30B-bf16"], 20, 30))
    assert m.run(only=["rogue"], results=str(tmp_path / "store")) == 1
    assert sessions == []


def test_route_coverage_is_judged_over_the_complete_routes_set_only():
    import route_checks as rc

    every = sorted(rc.served_routes(exclude_needs=("native",)))
    full = {k: {"verified_served_routes": every} for k in m.ROUTE_KEYS}
    assert m.route_coverage(full, m.ROUTE_KEYS) == []
    short = {k: {"verified_served_routes": every[:-1]} for k in m.ROUTE_KEYS}
    assert m.route_coverage(short, m.ROUTE_KEYS) == [
        f"route has no passing SERVED check: {every[-1]}"
    ]
    # a run that selected part of the routes keys cannot judge coverage (it says nothing, not PASS)
    assert m.route_coverage(short, ["routes"]) == []


def test_routes_keys_are_the_six_of_the_retired_sweep():
    assert set(m.ROUTE_KEYS) == {k for k in m.PLAN if k.startswith("routes")}


# -- the helper side


def test_worker_reports_the_job_output_and_device(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("M3_MODELS", str(tmp_path))
    monkeypatch.setenv("GPUQ_DEVICE", "m3")
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    class Done:
        pid = 1

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **k):
        Path(argv[argv.index("--out") + 1]).write_text(
            json.dumps(GOOD)
        )  # the job writes its output
        return Done()

    monkeypatch.setattr(m.subprocess, "Popen", fake_popen)
    assert m.worker("units") == 0
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith(m.RECORD)][
        0
    ]
    rec = json.loads(line[len(m.RECORD) :])
    assert rec["device"] == "m3" and rec["rc"] == 0 and rec["output"] == GOOD
    assert m.judge_record(0, [line[len(m.RECORD) :]])[0] == "PASS"
    assert (
        list(tmp_path.glob("m3sweep-units-*")) == []
    )  # the job's output file is removed after it is read


def test_worker_timeout_kills_the_job_and_is_infra(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("M3_MODELS", str(tmp_path))
    monkeypatch.setenv("GPUQ_DEVICE", "m3")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    killed = []

    class Hung:
        pid = 4242

        def wait(self, timeout=None):
            if timeout is not None and not killed:
                raise subprocess.TimeoutExpired("job", timeout)
            return -15

    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **k: Hung())
    monkeypatch.setattr(m.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    assert m.worker("units", timeout_min=0.001) == 0
    assert killed and killed[0][0] == 4242
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith(m.RECORD)][
        0
    ]
    got, problems, _ = m.judge_record(0, [line[len(m.RECORD) :]])
    assert got == "INFRA" and problems


def test_worker_refuses_to_run_outside_the_lane(monkeypatch):
    monkeypatch.delenv("M3_MODELS", raising=False)
    with pytest.raises(SystemExit):
        m.worker("units")


# -- the local side's plumbing


def test_dry_run_prints_the_plan_and_creates_nothing(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(m, "BUILD", tmp_path / "build")
    assert m.run(only=["units"], dry_run=True) == 0
    out = capsys.readouterr().out
    try:
        plan = json.loads(out)
    except ValueError as e:
        raise AssertionError(f"stdout was not only the plan: {out[:600]!r}") from e
    assert plan[0]["key"] == "units" and plan[0]["argv"][0] == "python"
    assert not (tmp_path / "build").exists()


def test_select_is_plan_order_and_rejects_unknown_keys():
    assert m.select(["units,env"]) == ["env", "units"]
    assert m.select(None) == list(m.PLAN)
    with pytest.raises(ValueError):
        m.select(["env", "wire"])


def test_clean_worktree_is_the_committed_ref_not_the_checkout(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *args,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    (repo / "settings.py").write_text("committed = 1\n")
    git("add", "settings.py")
    git("commit", "-q", "-m", "base")
    sha = git("rev-parse", "HEAD")
    (repo / "settings.py").write_text("uncommitted = 2\n")
    (repo / "scratch.txt").write_text("untracked\n")
    wt = m.clean_worktree(repo, sha, tmp_path / "out" / "src")
    assert (Path(wt) / "settings.py").read_text() == "committed = 1\n"
    assert not (Path(wt) / "scratch.txt").exists()
    assert (
        repo / "settings.py"
    ).read_text() == "uncommitted = 2\n"  # the checkout keeps its edits
    git("worktree", "remove", "--force", wt)
