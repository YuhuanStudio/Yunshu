"""Every retained test server crosses the shared hermetic environment boundary."""

from pathlib import Path

import pytest

from tests.support.server_launch_scan import census, launches

ROOT = Path(__file__).resolve().parents[2]
# May only shrink: this file is being repaired concurrently by its SPEC-200 owner.
EXCEPTIONS = {
    "scripts/research/speed_vs_stock.py": "SPEC-200 / rsi-1 ownership; SPEC-202 explicitly says leave it"
}


def test_every_server_launcher_uses_the_environment_helper():
    # source-scan: repository-wide structural guard; never import or start server code.
    assert EXCEPTIONS.keys() <= {"scripts/research/speed_vs_stock.py"}
    assert all(EXCEPTIONS.values())
    rows = list(census(ROOT))
    bad = [
        (p, line, kind)
        for p, line, kind, protected in rows
        if not protected and p not in EXCEPTIONS
    ]
    assert not bad, bad
    assert all(
        any(p == exception and not safe for p, _, _, safe in rows)
        for exception in EXCEPTIONS
    ), "remove repaired exceptions"


@pytest.mark.parametrize(
    "command",
    [
        "['python', '-m', 'yunshu_cli', 'serve']",
        "['uvicorn', 'yunshu_gateway.main:app']",
    ],
)
def test_guard_resolves_commands_and_environment_instead_of_accepting_an_import(
    command,
):
    unsafe = f"from yunshu_verify.hermetic import server_env\ncmd = {command}\nsubprocess.Popen(cmd, env=dict(os.environ))\n"
    assert launches(unsafe) == [(3, "process", False)]
    safe = unsafe.replace("dict(os.environ)", "server_env()")
    assert launches(safe) == [(3, "process", True)]


def test_guard_requires_isolation_in_the_scope_that_enters_the_server():
    source = "def unused():\n    scrub(in_place=True)\ndef serve():\n    from yunshu_cli import main\n    main()\n"
    assert launches(source) == [(4, "in-process", False)]
    assert launches(
        source.replace("def serve():\n", "def serve():\n    scrub(in_place=True)\n")
    ) == [(5, "in-process", True)]


@pytest.mark.parametrize(
    "script",
    [
        "scripts/dev/transport_smoke.py",
        "scripts/realmodel/smoke_api_extensions.py",
        "scripts/research/capmatrix_serve.py",
        "scripts/release/install_smoke.py",
    ],
)
def test_fake_process_receives_no_user_home_mcp_or_client_credentials(
    script, monkeypatch, tmp_path
):
    import runpy
    import subprocess
    import sys

    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.setenv("HOME", str(caller))
    monkeypatch.setenv("YUNSHU_HOME", str(caller / ".yunshu"))
    monkeypatch.setenv("YUNSHU_MCP_SERVERS", "private")
    monkeypatch.setenv("YUNSHU_MCP_CONFIG", "private")
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(caller / "cache"))
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "HF_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CUSTOM_API_KEY",
        "SLACK_BOT_TOKEN",
        "NOTION_TOKEN",
        "CUSTOM_SECRET",
    ):
        monkeypatch.setenv(key, "private")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "model-cache"))
    monkeypatch.syspath_prepend(str(ROOT / "python"))
    namespace = runpy.run_path(str(ROOT / script), run_name="spec202_fake")
    seen = {}

    class LaunchedError(Exception):
        pass

    def fake_process(command, **kwargs):
        seen.update(kwargs["env"])
        raise LaunchedError

    monkeypatch.setattr(subprocess, "Popen", fake_process)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            script,
            "--engine",
            "yunshu",
            "--model",
            "unused",
            "--out",
            str(tmp_path / "run"),
        ],
    )
    with pytest.raises(LaunchedError):
        if script.endswith("transport_smoke.py"):
            namespace["start_server"]("unused", [])
        elif script.endswith("smoke_api_extensions.py"):
            namespace["start_server"]()
        elif script.endswith("install_smoke.py"):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    script,
                    "--yunshu",
                    "unused",
                    "--model",
                    "unused",
                    "--home",
                    str(tmp_path / "run"),
                ],
            )
            namespace["main"]()
        else:
            namespace["main"]()
    assert not Path(seen["HOME"]).is_relative_to(caller)
    assert not Path(seen.get("YUNSHU_HOME", seen["HOME"])).is_relative_to(caller)
    assert seen["HF_HOME"] == str(tmp_path / "model-cache")
    assert not any(k.startswith("YUNSHU_MCP_") for k in seen)
    assert "private" not in seen.values()
    assert "YUNSHU_APC_DISK_DIR" not in seen or not Path(
        seen["YUNSHU_APC_DISK_DIR"]
    ).is_relative_to(caller)


def test_shell_entry_execs_only_with_explicit_clean_declarations(monkeypatch, tmp_path):
    import os

    from yunshu_verify import hermetic

    monkeypatch.setenv("HOME", str(tmp_path / "caller"))
    monkeypatch.setenv("YUNSHU_MCP_SERVERS", "private")
    monkeypatch.setenv("OPENAI_API_KEY", "private")
    monkeypatch.setenv("YUNSHU_CONSOLE", "0")
    seen = {}
    monkeypatch.setattr(
        os, "execvpe", lambda exe, argv, env: seen.update(exe=exe, argv=argv, env=env)
    )
    hermetic.main(
        [
            "--keep",
            "YUNSHU_CONSOLE",
            "--keep",
            "OPENAI_API_KEY",
            "--keep",
            "YUNSHU_MCP_SERVERS",
            "--",
            "python",
            "-m",
            "yunshu_cli",
            "serve",
        ]
    )
    assert seen["argv"] == ["python", "-m", "yunshu_cli", "serve"]
    assert seen["env"]["YUNSHU_CONSOLE"] == "0"
    assert "private" not in seen["env"].values()
    assert seen["env"]["HOME"] != str(tmp_path / "caller")


def test_hooked_entry_isolation_keeps_parent_declarations_without_restoring_user_state(
    monkeypatch, tmp_path
):
    import os

    from yunshu_verify import hermetic

    monkeypatch.setattr(
        os,
        "environ",
        {
            "HOME": str(tmp_path / "caller"),
            "YUNSHU_MCP_SERVERS": "private",
            "OPENAI_API_KEY": "private",
        },
    )
    env = hermetic.server_env(
        str(tmp_path / "run"),
        {
            "YUNSHU_CONSOLE": "0",
            "YUNSHU_HOME": str(tmp_path / "caller"),
            "YUNSHU_MCP_SERVERS": "private",
        },
    )
    monkeypatch.setattr(os, "environ", env.copy())
    hermetic.scrub(in_place=True)
    assert os.environ["HOME"] == env["HOME"]
    assert os.environ["YUNSHU_CONSOLE"] == "0"
    assert "YUNSHU_HOME" not in os.environ
    assert "private" not in os.environ.values()


def test_launch_registry_uses_the_shared_environment_for_hostile_input(
    monkeypatch, tmp_path
):
    import os
    import runpy

    monkeypatch.syspath_prepend(str(ROOT / "python"))
    registry = runpy.run_path(str(ROOT / "scripts/research/bench_engines.py"))
    caller = tmp_path / "caller"
    base = {
        **os.environ,
        "HOME": str(caller),
        "YUNSHU_HOME": str(caller / ".yunshu"),
        "YUNSHU_MCP_SERVERS": "private",
        "OPENAI_API_KEY": "private",
        "HF_TOKEN": "private",
    }
    launch = registry["build_launch"]("yunshu-main", 18991, tmp_path / "run", base)
    assert Path(launch.env["HOME"]) == tmp_path / "run"
    assert "private" not in launch.env.values()
    assert "YUNSHU_HOME" not in launch.env
    assert launch.env["HF_HOME"] == str(caller / ".cache/huggingface")


def test_external_harness_environment_cannot_reintroduce_inherited_switches(
    monkeypatch, tmp_path
):
    from yunshu_verify import hermetic

    monkeypatch.setenv("HOME", str(tmp_path / "caller"))
    monkeypatch.setenv("YUNSHU_OBSERVE", "1")
    env = hermetic.server_env(
        base={
            "HOME": str(tmp_path / "run"),
            "YUNSHU_OBSERVE": "1",
            "YUNSHU_CONSOLE": "0",
            "YUNSHU_MCP_SERVERS": "private",
            "OPENAI_API_KEY": "private",
        }
    )
    assert env["HOME"] == str(tmp_path / "run")
    assert env["YUNSHU_CONSOLE"] == "0"
    assert "YUNSHU_OBSERVE" not in env
    assert "private" not in env.values()


def test_guard_covers_hooked_uvicorn_and_commands_returned_by_methods():
    source = (
        'def serve():\n    import uvicorn\n    uvicorn.run("yunshu_gateway.main:app")\n'
    )
    assert launches(source) == [(3, "in-process", False)]
    source = 'class Server:\n    def command(self):\n        return ["yunshu", "serve"]\n    def start(self):\n        subprocess.Popen(self.command(), env={})\n'
    assert launches(source) == [(5, "process", False)]
