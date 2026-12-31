"""Verification processes are hermetic: no verify code reads the user's real ~/.yunshu/config.toml or inherits YUNSHU_* settings."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.gateway_registry import registry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import hermetic  # noqa: E402
from yunshu_verify.refequiv import runner  # noqa: E402


def test_scrub_drops_user_settings_and_uses_a_fresh_home(tmp_path):
    base = {
        "HOME": str(tmp_path / "real"),
        "YUNSHU_APC_DISK_DIR": "/x",
        "YUNSHU_CONFIG": "/y",
        "OPENAI_API_KEY": "k",
        "PATH": "/bin",
    }
    env, home = hermetic.scrub({hermetic.OLD_PREFIX + "APC_DISK": "0"}, base=base)
    assert (
        env["HOME"] == home != base["HOME"]
        and Path(home).is_dir()
        and not list(Path(home).iterdir())
    )
    assert (
        {k for k in env if k.startswith("YUNSHU_")}
        == {hermetic.OLD_PREFIX + "APC_DISK"}
        and "OPENAI_API_KEY" not in env
        and env["PATH"] == "/bin"
    )
    assert env["HF_HOME"] == str(tmp_path / "real" / ".cache" / "huggingface")


def test_a_user_config_file_with_apc_disk_keys_is_invisible_to_a_scrubbed_process(
    tmp_path,
):
    real = tmp_path / "real"
    (real / ".yunshu").mkdir(parents=True)
    (real / ".yunshu" / "config.toml").write_text(
        'YUNSHU_APC_DISK_GB = "9"\nYUNSHU_APC_DISK_DIR = "/leak"\n'
    )
    env, _ = hermetic.scrub(
        {"PYTHONPATH": str(ROOT / "python")},
        base={"HOME": str(real), "PATH": "/usr/bin:/bin"},
    )
    code = "from yunshu_engine import settings as s; print(s.raw('YUNSHU_APC_DISK_DIR')[1], s.user_config_path().is_file())"
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ["default", "False"]
    leaky = {
        **env,
        "HOME": str(real),
    }  # the control: the unscrubbed HOME does read the file
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=leaky,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == ["file", "True"]


def test_undeclared_flags_file_and_env_sources_only():
    rows = [
        {"name": "A", "source": "file", "value": 1},
        {"name": "B", "source": "env", "value": 1},
        {"name": "C", "source": "cli", "value": 1},
        {"name": "D", "source": "default", "value": 1},
    ]
    assert hermetic.undeclared(rows, {"B"}) == ["A"]
    assert set(hermetic.non_default(rows)) == {"A", "B", "C"}


def test_refequiv_worker_gets_the_scrubbed_environment_and_fails_on_an_undeclared_setting(
    monkeypatch, tmp_path
):
    seen = {}
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", "/leak")

    class P:
        stdout = None

        def __init__(self, *a, **k):
            seen["env"] = k["env"]
            self.stdout = self
            self.stdin = self

        def readline(self):
            return (
                json.dumps(
                    {
                        "ready": {
                            "settings_rows": [
                                {"name": "YUNSHU_X", "source": "file", "value": 1}
                            ]
                        }
                    }
                )
                + "\n"
            )

        def write(self, *_):
            pass

        def flush(self):
            pass

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", P)
    with pytest.raises(RuntimeError, match="undeclared settings"):
        runner.Worker(
            str(tmp_path), str(tmp_path / "m"), "mtp", 1024, tmp_path / "w.log"
        )
    env = seen["env"]
    assert (
        "YUNSHU_APC_DISK_DIR" not in env
        and env[hermetic.OLD_PREFIX + "APC_DISK"] == "0"
        and env["HOME"] != str(Path.home())
    )


def test_no_verify_code_names_the_real_user_config_path():
    allowed = {
        "hermetic.py",
        "settings_contract.py",
        "quality_installation.py",
    }  # rule, throwaway HOME, and read-only installation evidence (never capture settings)
    pat = re.compile(r"config\.toml|expanduser\(|Path\.home\(\)|\.yunshu/")
    bad = []
    for f in [
        *(ROOT / "python" / "yunshu_verify").rglob("*.py"),
        *(ROOT / "scripts" / "kldcap").rglob("*.py"),
    ]:
        if f.name in allowed or "tinyarch" in f.parts:
            continue
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if pat.search(line) and not line.lstrip().startswith("#"):
                bad.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()[:100]}")
    assert not bad, "verify code that reads the real user path:\n" + "\n".join(bad)


def test_both_spellings_of_the_apc_disk_switch_are_declared_and_a_renamed_registry_passes_the_hidden_setting_check():
    # a fake post-rename registry: the tier is YUNSHU_APC_DISK (default True), read from the environment the Worker declared
    post_rename = [
        {"name": "YUNSHU_APC_DISK", "source": "env", "value": False},
        {"name": "YUNSHU_APC_DISK_DIR", "source": "default", "value": ""},
    ]
    declared = {
        k
        for k in hermetic.scrub(hermetic.APC_DISK_OFF, base={})[0]
        if k.startswith("YUNSHU_")
    }
    assert {hermetic.OLD_PREFIX + "APC_DISK", "YUNSHU_APC_DISK"} <= declared
    assert hermetic.undeclared(post_rename, declared) == []
    leaked = [
        *post_rename,
        {"name": "YUNSHU_APC_DISK_DIR", "source": "file", "value": "/leak"},
    ]  # a user-file key is still caught
    assert hermetic.undeclared(leaked, declared) == ["YUNSHU_APC_DISK_DIR"]
    old_tree = [
        {"name": hermetic.OLD_PREFIX + "APC_DISK", "source": "env", "value": False}
    ]
    assert hermetic.undeclared(old_tree, declared) == []


def _server(env, argv=None):
    from yunshu_verify.target import Server

    s = object.__new__(Server)
    s._env, s._argv, s.url = env, argv, "http://x"
    return s


def _config(monkeypatch, rows, status=200):
    from types import SimpleNamespace

    from yunshu_verify import target

    monkeypatch.setattr(
        target.httpx,
        "get",
        lambda *a, **k: SimpleNamespace(
            status_code=status, json=lambda: {"settings": rows}
        ),
    )


def test_server_effective_settings_are_recorded_and_an_undeclared_file_setting_fails_closed(
    monkeypatch,
):
    rows = [
        {"name": "YUNSHU_DRAFT", "source": "cli", "value": "mtp"},
        {"name": "YUNSHU_A", "source": "default", "value": 1},
    ]
    _config(monkeypatch, rows)
    assert _server({"YUNSHU_DRAFT": "mtp"})._read_effective() == {
        "YUNSHU_DRAFT": ["mtp", "cli"]
    }
    _config(
        monkeypatch,
        [
            *rows,
            {"name": "YUNSHU_APC_DISK_DIR", "source": "file", "value": "/leak"},
        ],
    )
    with pytest.raises(RuntimeError, match="undeclared settings"):
        _server({})._read_effective()
    _config(monkeypatch, rows, status=403)
    with pytest.raises(RuntimeError, match="cannot read"):
        _server({})._read_effective()
    assert _server({}, argv=["stand-in"])._read_effective() is None


def test_a_failed_effective_settings_check_ends_wait_ready_at_once(monkeypatch):
    from types import SimpleNamespace

    from yunshu_verify import target

    s = _server({})
    s.model_dir, s.model_id, s._lost = Path("/x"), "", set()
    s.proc = SimpleNamespace(poll=lambda: None)
    s.port, s.log = 1, Path("/nonexistent.log")
    s._owns_port = (
        lambda: True
    )  # the fake process listens on no real port; this test is about the effective-settings check
    answers = {"/health/ready": {"ready": True}, "/v1/models": {"data": [{"id": "m"}]}}
    monkeypatch.setattr(
        target.httpx,
        "get",
        lambda url, **k: SimpleNamespace(
            status_code=403 if "/v1/yunshu/config" in url else 200,
            json=lambda: answers[url.removeprefix("http://x")],
        ),
    )
    monkeypatch.setattr(target, "POLL_S", 0.01)
    with pytest.raises(target.LoadFailedError, match="effective settings"):
        s.wait_ready(timeout=5)


def test_effective_settings_route_exists_in_the_real_gateway_router_and_the_server_reader_parses_it(
    monkeypatch,
):
    """T0 against the real router (not a fake that agrees with the code): the path the verify Server reads is served by the gateway's own yunshu
    router mounted the way main.py mounts it, answers an admin token, and ``Server._read_effective`` parses what it really returns. (main.py itself is
    not imported: it pulls in MLX, which a local pytest must not.)"""
    # source-scan: main.py cannot be imported here (it pulls in MLX); its router mount line is checked as text, the route itself runs
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from yunshu_gateway.routers import yunshu as yunshu_router
    from yunshu_verify import target

    main_src = (ROOT / "python" / "yunshu_gateway" / "main.py").read_text()
    assert (
        'app.include_router(yunshu_mod.router, prefix="/v1")' in main_src
    )  # the mounting this test copies
    import os

    for k in [
        k for k in os.environ if k.startswith("YUNSHU_")
    ]:  # this pytest process is the "server": give it a hermetic environment
        monkeypatch.delenv(k)
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "t0-admin-token")
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(yunshu_router.router, prefix="/v1")
    client = TestClient(app)
    path = "/v1/yunshu/config"
    r = client.get(
        path,
        params={"include": "all"},
        headers={"Authorization": "Bearer t0-admin-token"},
    )
    assert r.status_code == 200 and r.json()["settings"], r.text[:200]
    assert client.get(path).status_code in (
        401,
        403,
    )  # the token matters: Server sends its own
    assert (
        client.get("/yunshu/config").status_code == 404
    )  # the wrong path of the first live run

    seen = {}

    def get(url, params=None, headers=None, **k):
        seen["path"] = url.removeprefix("http://x")
        return client.get(seen["path"], params=params, headers=headers)

    monkeypatch.setattr(target.httpx, "get", get)
    got = _server({"YUNSHU_AUTH_TOKEN": "t0-admin-token"}, argv=None)._read_effective()
    assert seen["path"] == path and isinstance(got, dict)


def test_a_test_home_inside_another_test_home_is_allowed(tmp_path, monkeypatch):
    """The helper Mac runs every job in a home of its own; the servers a job starts have theirs inside it. Inside a person's
    home none may be."""
    outer, inner = tmp_path / "job", tmp_path / "job" / "server"
    inner.mkdir(parents=True)
    base = {"HOME": str(outer), "PATH": "/usr/bin"}
    with pytest.raises(ValueError, match="folder of its own"):
        hermetic.scrub(base=base, home=str(inner))
    marked = {**base, "VERIFY_HERMETIC_HOME": str(outer.resolve())}
    env, home = hermetic.scrub(base=marked, home=str(inner))
    assert home == env["HOME"] == str(inner.resolve())
    # the way a job's server is started
    monkeypatch.setenv("HOME", str(outer))
    monkeypatch.delenv("VERIFY_HERMETIC_HOME", raising=False)
    with pytest.raises(ValueError, match="folder of its own"):
        hermetic.server_env(str(inner))
    monkeypatch.setenv("VERIFY_HERMETIC_HOME", str(outer.resolve()))
    assert hermetic.server_env(str(inner))["HOME"] == str(inner.resolve())
