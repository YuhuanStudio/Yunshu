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


def test_a_gate_submit_passes_the_gate_flag(tmp_path):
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
