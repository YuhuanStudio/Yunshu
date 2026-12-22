from pathlib import Path

from scripts.research import s52_flashnext as s


def test_record_then_replay_share_one_file(tmp_path):
    rec = s.check_cmd("py", "/m", "http://u", tmp_path, "record", 18993)
    rep = s.check_cmd("py", "/m", "http://u", tmp_path, "replay", 18993)
    assert rec[rec.index("--record") + 1] == rep[rep.index("--replay") + 1]
    assert rec[rec.index("--stock-port") + 1] == "18993"
    assert rec[rec.index("--output") + 1] != rep[rep.index("--output") + 1]


def test_server_env_is_isolated():
    env = s.server_env(Path("/x/out"), {"HOME": "/Users/me", "PATH": "/bin"})
    assert env["HOME"] == "/x/out/home"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["PATH"] == "/bin"
    assert env["PYTHONPATH"].endswith("/python")
