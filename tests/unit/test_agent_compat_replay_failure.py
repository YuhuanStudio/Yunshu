"""The replay keeps the failure payload of every request that did not pass, and fails closed without one."""

import sys

from tests.support.harness_path import harness_path

sys.path.insert(0, str(harness_path("agent_compat")))
import replay_failure as rf  # noqa: E402

FAILED = (
    "response.failed",
    {
        "type": "response.failed",
        "response": {
            "status": "failed",
            "error": {"code": "server_error", "message": "boom"},
        },
    },
)
EVENTS = [("response.created", {"type": "response.created"}), FAILED]


def test_failed_stream_keeps_error_object_and_log_tail(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("\n".join(f"line {i}" for i in range(100)))
    rec = {"status": 200, "problems": ["terminal event response.failed"]}
    rf.attach(rec, EVENTS, "", log)
    f = rec["failure"]
    assert f["errors"] == [{"code": "server_error", "message": "boom"}]
    assert "response.failed" in f["terminal"]
    assert f["server_log"].splitlines()[-1] == "line 99"
    assert len(f["server_log"].splitlines()) == rf.LOG_LINES
    assert rec["problems"] == ["terminal event response.failed"]


def test_passing_request_is_left_alone():
    rec = {"status": 200, "problems": []}
    rf.attach(rec, [("response.created", {})], "", None)
    assert "failure" not in rec


def test_http_error_body_and_unreadable_log():
    rec = {"status": 500, "problems": []}
    rf.attach(rec, None, '{"error": {"message": "bad"}}', None)
    assert rec["failure"]["body"] == '{"error": {"message": "bad"}}'
    assert rec["failure"]["server_log"].startswith("unavailable")


def test_exception_is_recorded():
    rec = {"status": -1, "error": "ReadTimeout()"}
    rf.attach(rec, None, "", None)
    assert rec["failure"]["exception"] == "ReadTimeout()"
    assert not rec.get("problems")


def test_no_payload_is_a_problem_not_a_pass():
    # a failed terminal event without any error object, and an empty failing reply
    rec = {"status": 200, "problems": ["terminal event response.failed"]}
    bare = [("response.failed", {"type": "response.failed", "response": {}})]
    rf.attach(rec, bare, "", None)
    assert any("failure payload not recorded" in p for p in rec["problems"])
    rec = {"status": 502, "problems": []}
    rf.attach(rec, None, "", None)
    assert any("failure payload not recorded" in p for p in rec["problems"])


def test_websocket_skip_is_not_a_failure():
    rec = {"status": 0, "skipped": "websocket upgrade"}
    rf.attach(rec, None, "", None)
    assert "failure" not in rec


def test_server_log_is_sliced_to_the_failing_request(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("earlier request line\n")
    start = rf.log_size(log)
    with log.open("a") as f:
        f.write("boom while serving the failing request\n")
    end = rf.log_size(log)
    with log.open("a") as f:
        f.write("a later request\n")
    rec = {"status": 200, "problems": ["terminal event response.failed"]}
    rf.attach(rec, EVENTS, "", log, (start, end))
    assert rec["failure"]["server_log"] == "boom while serving the failing request"
    assert rf.log_size(tmp_path / "missing") is None


def test_job_log_path_follows_gpuq_dir(tmp_path, monkeypatch):
    import agentcompat as ac

    (tmp_path / "logs").mkdir()
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    assert ac.job_log_path("j1") is None
    (tmp_path / "logs" / "j1.log").write_text("x")
    assert ac.job_log_path("j1") == tmp_path / "logs" / "j1.log"
