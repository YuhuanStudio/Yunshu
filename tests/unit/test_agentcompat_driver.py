"""agentcompat driver helpers: every new census item must be named in AGENT_COMPAT.md; verdict is fail-closed."""

import sys

from tests.support.harness_path import harness_path

sys.path.insert(0, str(harness_path("agent_compat")))
import agentcompat as ac  # noqa: E402
import census_diff as cd  # noqa: E402


def test_doc_gaps_names_every_new_item():
    new = {
        "header_values": ["anthropic-beta=thinking-display-updates-2026-08-18"],
        "fields": ["/v1/messages thinking.display"],
        "headers": ["x-opencode-session-id"],
        "endpoints": ["POST /v1/foo?beta"],
    }
    assert len(ac.doc_gaps(new, "")) == 4
    doc = "thinking-display-updates-2026-08-18 thinking.display x-opencode-session-id /v1/foo"
    assert ac.doc_gaps(new, doc) == []
    assert len(ac.doc_gaps(new, "thinking.display")) == 3


def test_census_signature_diff(tmp_path):
    def mk(name, beta, extra):
        d = tmp_path / name / "s"
        d.mkdir(parents=True)
        body = {"model": "m", "thinking": {"type": "adaptive", **extra}}
        (d / "requests.jsonl").write_text(
            __import__("json").dumps(
                {
                    "method": "POST",
                    "path": "/v1/messages?beta=true",
                    "headers": {"anthropic-beta": beta, "Host": "x"},
                    "body": body,
                }
            )
            + "\n"
        )
        return tmp_path / name

    old, new = mk("old", "a,b", {}), mk("new", "a,b,c", {"display": "updates"})
    d = cd.diff(cd.signature(old), cd.signature(new))
    assert d["header_values"] == ["anthropic-beta=c"]
    assert d["fields"] == ["/v1/messages thinking.display"]
    assert cd.diff(cd.signature(new), cd.signature(old)) == {}


def test_run_watched_kills_client_when_tunnel_drops():
    import subprocess

    tunnel = subprocess.Popen(["sleep", "1"])
    rc, text = ac.run_watched(["sleep", "60"], tunnel, 60)
    assert rc == 125 and "TUNNEL DROPPED" in text


def test_run_watched_times_out():
    import subprocess

    tunnel = subprocess.Popen(["sleep", "30"])
    try:
        rc, text = ac.run_watched(["sleep", "60"], tunnel, 1)
    finally:
        tunnel.kill()
    assert rc == 124 and "TIMEOUT" in text


def test_replay_thin_keeps_last_request():
    import replay

    assert replay.thin(list(range(6)), 2) == [0, 5]
    assert replay.thin(list(range(6)), 0) == list(range(6))


def test_submit_env_drops_yvp_and_leads_the_harness_python(monkeypatch):
    monkeypatch.setattr(ac, "PY", "/opt/harness-venv/bin/python")
    monkeypatch.setenv("YVP_GATE_PORT", "9")
    monkeypatch.setenv("KEEP_ME", "1")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    env = ac._submit_env()
    assert "YVP_GATE_PORT" not in env and env["KEEP_ME"] == "1"
    head, _, rest = env["PATH"].partition(":")
    assert head == "/opt/harness-venv/bin" and rest == "/usr/bin:/bin"


def test_m3_log_tail_keeps_the_whole_job_log(tmp_path, monkeypatch):
    class R:
        stdout = "\n".join(f"l{i}" for i in range(100))

    seen = []
    monkeypatch.setattr(ac, "run", lambda cmd, **kw: seen.append(cmd) or R())
    dest = tmp_path / "s.log"
    tail = ac.m3_log_tail("job-1", dest, lines=3)
    assert tail == ["l97", "l98", "l99"]
    assert dest.read_text().endswith("l99") and seen[0][-2:] == ["log", "job-1"]
    R.stdout = ""
    assert ac.m3_log_tail("job-1", dest) == ["(the gpuq job log is empty)"]
