"""A newer head of the same gate on the same line replaces the older queued job; started jobs and other lines are left alone."""

import json

from yunshu_verify import gpuq


def _job(d, jid, label, cwd, state="pending", started=None):
    (d / f"{jid}.json").write_text(
        json.dumps(
            {"id": jid, "label": label, "cwd": cwd, "state": state, "started": started}
        )
    )


def test_supersede_key_drops_commit_shas_only():
    a = gpuq.supersede_key("verify2-refequiv-glm-5.3-56944c8-abcdef012-43c814")
    b = gpuq.supersede_key("verify2-refequiv-glm-5.3-1111111-2222222-43c814")
    assert a == b == "verify2-refequiv-glm-5.3-43c814"
    assert (
        gpuq.supersede_key("verify2-refequiv-glm-5.3-1111111-2222222-ffffff") != a
    )  # another configuration


def test_only_queued_jobs_of_the_same_line_and_gate_are_superseded(tmp_path):
    q = gpuq.Gpuq(binary="true", jobs_dir=tmp_path)
    _job(
        tmp_path, "j1", "verify2-refequiv-m-aaaaaaa-bbbbbbb-43c814", "/wt/a"
    )  # older head, queued: replaced
    _job(
        tmp_path,
        "j2",
        "verify2-refequiv-m-aaaaaaa-ccccccc-43c814",
        "/wt/a",
        state="running",
        started=5.0,
    )  # started: kept
    _job(
        tmp_path, "j3", "verify2-refequiv-m-aaaaaaa-ddddddd-43c814", "/wt/b"
    )  # another line: kept
    _job(
        tmp_path, "j4", "verify2-refequiv-other-aaaaaaa-bbbbbbb-43c814", "/wt/a"
    )  # another model: kept
    _job(
        tmp_path,
        "j5",
        "verify2-refequiv-m-aaaaaaa-eeeeeee-43c814",
        "/wt/a",
        state="done",
    )  # finished: kept
    assert q.superseded_by(
        "verify2-refequiv-m-aaaaaaa-fffffff-43c814", "/wt/a", "jnew"
    ) == ["j1"]


def test_a_gate_submit_passes_the_gate_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(gpuq, "current_line", lambda: "")
    q = gpuq.Gpuq(binary="/bin/echo", jobs_dir=tmp_path)
    q.gate = True
    # /bin/echo prints its argv, so the "job id" is the last token: the command line carries --gate before the separator
    out = []
    import subprocess

    real = subprocess.run
    try:
        subprocess.run = lambda cmd, **k: (
            out.append(cmd) or real(["/bin/echo", "jid"], **k)
        )
        q.submit("l", ["x"], timeout_min=30, mem_gb=1)
    finally:
        subprocess.run = real
    assert "--gate" in out[0] and out[0].index("--gate") < out[0].index("--")


def test_the_gate_stamp_is_not_part_of_the_supersede_key():
    a = gpuq.supersede_key("rel-gate-1a2b3c4d-serve-27b-t54321")
    b = gpuq.supersede_key("rel-gate-9f8e7d6c-serve-27b-t10002")
    assert a == b == "rel-gate-serve-27b"
    assert gpuq.supersede_key("rel-gate-9f8e7d6c-apc-t10002") != a  # another stage


def test_a_job_from_a_pinned_snapshot_is_matched_by_its_line_not_its_cwd(tmp_path):
    q = gpuq.Gpuq(binary="true", jobs_dir=tmp_path)
    label = "rel-gate-1a2b3c4d-serve-27b-t54321"

    def job(jid, line, cwd):
        (tmp_path / f"{jid}.json").write_text(
            json.dumps(
                {
                    "id": jid,
                    "label": f"rel-gate-aaaaaaaa-serve-27b-t{jid}",
                    "cwd": cwd,
                    "state": "pending",
                    "env": {gpuq.LINE_ENV: line} if line else {},
                }
            )
        )

    job("11111", "line-a", "/snap/old")  # the same line, another tree: replaced
    job("22222", "line-b", "/snap/old")  # another line: kept
    job("33333", "", "/wt/a")  # an old job with no line: matched by cwd
    job("44444", "", "/wt/other")  # no line, another cwd: kept
    assert q.superseded_by(label, "/wt/a", "new", "line-a") == ["11111", "33333"]
    # a submitter that cannot name its line keeps the cwd rule
    assert q.superseded_by(label, "/wt/a", "new", "") == ["33333"]


def test_every_submit_records_its_line_in_the_job_env(tmp_path, monkeypatch):
    import subprocess

    seen = []
    monkeypatch.setattr(gpuq, "current_line", lambda: "line-a")
    real = subprocess.run

    def fake_run(cmd, **k):
        # Only the submit invocations are the contract. An unrelated subprocess.run from another
        # thread of the worker (a leftover daemon of an earlier test) must not land here: the
        # positional seen[1] read as None twice in six full-suite runs (12-14) while this test
        # passed 6/6 alone and 20/20 in a local loop.
        if isinstance(cmd, list) and len(cmd) > 1 and cmd[1] == "submit":
            seen.append(k.get("env"))
        return real(["/bin/echo", "jid"], **{**k, "env": None})

    monkeypatch.setattr(subprocess, "run", fake_run)
    q = gpuq.Gpuq(binary="/bin/echo", jobs_dir=tmp_path)
    q.submit("l-aaaaaaa", ["x"], timeout_min=30, mem_gb=1, supersede=True)
    q.submit("l", ["x"], timeout_min=30, mem_gb=1)
    # every submit records its line (gpuq status groups by it), exactly once per submit
    assert len(seen) == 2
    assert all(env and env[gpuq.LINE_ENV] == "line-a" for env in seen)
