"""CPU-only UX regression tests: no downloads, launchd or model execution."""

import importlib
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from yunshu_cli import app
from yunshu_engine import model_discovery as discovery
from yunshu_engine import settings

runner = CliRunner()
model = importlib.import_module("yunshu_cli.model")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    settings.clear_overrides()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("YUNSHU_MODELS_DIR", raising=False)
    monkeypatch.delenv("YUNSHU_MODEL", raising=False)
    monkeypatch.delenv("YUNSHU_GATEWAY_URL", raising=False)
    # Rich wraps every error box and path to the terminal width (80 when there is no tty): a tmp path under the M3's .m3-home/tmp/<job>/pytest-of-user is ~100 characters, and a wrap
    # inside "does not exist" failed test_output_in_a_missing_directory_is_refused_before_any_request on every M3 run of one job layout and passed on another. A fixed wide terminal
    # makes the output independent of where the tests run.
    monkeypatch.setenv("COLUMNS", "500")
    monkeypatch.setattr(discovery, "scan_hf_cache", lambda: [])
    monkeypatch.setattr(discovery, "model_type_name", lambda p: "LLM")
    yield
    settings.clear_overrides()


def checkpoint(path):
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"model_type":"llama"}')
    (path / "model.safetensors").write_bytes(b"weights")
    return path


@pytest.mark.parametrize("shell", ["zsh", "bash", "fish"])
def test_completions(shell):
    r = runner.invoke(app, ["--json", "completion", shell])
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    assert data["shell"] == shell
    assert "yunshu" in data["script"]


def test_completion_invalid():
    r = runner.invoke(app, ["--json", "completion", "invalid"])
    assert r.exit_code == 2
    assert "zsh" in json.loads(r.stdout)["error"]


def test_models_list_show_pull_and_rm(tmp_path):
    p = checkpoint(tmp_path / ".yunshu/models/org/test")
    for cmd in (
        ["models", "list", "--no-hf-cache"],
        ["models", "show", "org/test"],
        ["models", "pull", "org/test"],
    ):
        r = runner.invoke(app, ["--json", *cmd])
        assert r.exit_code == 0, r.output
        assert isinstance(json.loads(r.stdout), dict)
    r = runner.invoke(app, ["--json", "models", "rm", "org/test"])
    assert r.exit_code == 2
    assert p.exists()
    r = runner.invoke(app, ["--json", "models", "rm", "org/test", "--yes"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["removed"]
    assert not p.exists()


def test_rm_keeps_external_symlink(tmp_path):
    external = checkpoint(tmp_path / "external")
    base = tmp_path / ".yunshu/models"
    base.mkdir(parents=True)
    (base / "linked").symlink_to(external, target_is_directory=True)
    r = runner.invoke(app, ["--json", "models", "rm", "linked", "--yes"])
    assert r.exit_code == 2
    assert external.exists()


@pytest.mark.parametrize("repo", ["../test", "org/..", "org/.", "org\\bad/test"])
def test_pull_rejects_unsafe_repo(repo):
    r = runner.invoke(app, ["--json", "models", "pull", repo])
    assert r.exit_code == 2
    assert "repo id" in json.loads(r.stdout)["error"]


def test_setup_noninteractive_has_next_steps():
    r = runner.invoke(app, ["--json", "setup"])
    assert r.exit_code == 2
    assert len(json.loads(r.stdout)["next_steps"]) == 3


def test_setup_selects_complete_local_model(tmp_path, monkeypatch):
    p = checkpoint(tmp_path / ".yunshu/models/org/test")
    setup = importlib.import_module("yunshu_cli.setup")
    monkeypatch.setattr(setup, "_interactive", lambda: True)
    monkeypatch.setattr(setup.typer, "prompt", lambda *a, **kw: 1)
    r = runner.invoke(app, ["setup"])
    assert r.exit_code == 0, r.output
    assert str(p) in r.stdout


def test_service_logs_json(tmp_path, monkeypatch):
    service = importlib.import_module("yunshu_cli.service")
    log = tmp_path / "server.log"
    log.write_text("one\ntwo\nthree\n")
    monkeypatch.setattr(service, "log_file", lambda: log)
    r = runner.invoke(app, ["--json", "service", "logs", "-n", "2"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["lines"] == ["two", "three"]
    r = runner.invoke(app, ["--json", "service", "logs", "-f"])
    assert r.exit_code == 2
    assert "snapshot" in json.loads(r.stdout)["error"]


def test_json_output_does_not_leak_between_invocations():
    r = runner.invoke(app, ["--json", "models", "list", "--no-hf-cache"])
    assert json.loads(r.stdout)["models"] == []
    r = runner.invoke(app, ["models", "list", "--no-hf-cache"])
    assert "No models found" in r.stdout


def test_serve_without_model_is_actionable_json(monkeypatch):
    serve = importlib.import_module("yunshu_cli.serve")
    monkeypatch.setattr(serve, "_check_bind_address", lambda *a: None)
    r = runner.invoke(app, ["--json", "serve", "--port", "18999"])
    assert r.exit_code == 2
    assert json.loads(r.stdout)["next_steps"]


def test_json_chat_rejected_before_network():
    r = runner.invoke(app, ["--json", "chat"])
    assert r.exit_code == 2
    assert "complete" in json.loads(r.stdout)["error"]


def test_json_statusline(monkeypatch):
    module = importlib.import_module("yunshu_cli.statusline")
    monkeypatch.setattr(module, "fetch_status", lambda *a: None)
    monkeypatch.setattr(module, "_read_session", lambda: {})
    r = runner.invoke(app, ["--json", "statusline"])
    assert r.exit_code == 0, r.output
    assert "line" in json.loads(r.stdout)


def test_doctor_no_metal_and_new_storage_checks(monkeypatch):
    doctor = importlib.import_module("yunshu_gateway.diagnostics")
    monkeypatch.setattr(doctor, "check_platform", lambda: [])
    monkeypatch.setattr(doctor, "check_mlx", lambda: pytest.fail("Metal probe ran"))
    r = runner.invoke(app, ["--json", "doctor", "--no-metal", "--port", "18999"])
    assert r.exit_code == 0, r.output
    checks = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    assert checks["mlx"]["status"] == "warn"
    assert checks["Evals storage"]["status"] == "ok"
    assert checks["stored completions"]["status"] == "ok"


def command_paths():
    from typer.main import get_command

    root = get_command(app)

    def walk(cmd, prefix):
        yield prefix
        for name, child in getattr(cmd, "commands", {}).items():
            yield from walk(child, [*prefix, name])

    return list(walk(root, []))


@pytest.mark.parametrize("command", command_paths())
def test_every_command_has_help(command):
    r = runner.invoke(app, [*command, "--help"])
    assert r.exit_code == 0, (command, r.output)
    assert "Usage" in r.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["config"],
        ["config", "path"],
        ["config", "set", "max_loras", "2"],
        ["config", "unset", "max_loras"],
    ],
)
def test_config_global_json(args):
    r = runner.invoke(app, ["--json", *args])
    assert r.exit_code == 0, r.output
    assert isinstance(json.loads(r.stdout), dict)


def test_config_unknown_setting_json():
    r = runner.invoke(app, ["--json", "config", "set", "made_up", "1"])
    assert r.exit_code == 2
    assert "Unknown setting" in json.loads(r.stdout)["error"]


def test_bare_serve_guides_first_run(monkeypatch):
    serve = importlib.import_module("yunshu_cli.serve")
    monkeypatch.setattr(serve, "_check_bind_address", lambda *a: None)
    r = runner.invoke(app, ["--json", "serve"])
    assert r.exit_code == 2
    assert "next_steps" in json.loads(r.stdout)


def test_setup_downloads_selected_repo(tmp_path, monkeypatch):
    module = importlib.import_module("yunshu_cli.setup")
    monkeypatch.setattr(module, "_interactive", lambda: True)
    answers = iter([0, "org/test"])
    monkeypatch.setattr(module.typer, "prompt", lambda *a, **kw: next(answers))
    calls = []

    def fake_pull(repo, **kwargs):
        calls.append(repo)
        checkpoint(tmp_path / ".yunshu/models" / repo)

    monkeypatch.setattr(model, "pull", fake_pull)
    r = runner.invoke(app, ["setup"])
    assert r.exit_code == 0, r.output
    assert calls == ["org/test"]
    assert "yunshu serve -m" in r.stdout


def test_models_server_http_error_is_json(monkeypatch):
    import httpx

    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **kw: httpx.Response(
            401,
            json={"error": "unauthorized"},
            request=httpx.Request("GET", "http://localhost:18999/v1/models"),
        ),
    )
    r = runner.invoke(
        app, ["--json", "models", "list", "--url", "http://localhost:18999"]
    )
    assert r.exit_code == 1
    assert "401" in json.loads(r.stdout)["error"]


def test_doctor_no_metal_with_downloaded_model(tmp_path, monkeypatch):
    doctor = importlib.import_module("yunshu_gateway.diagnostics")
    p = checkpoint(tmp_path / ".yunshu/models/org/test")
    monkeypatch.setattr(doctor, "check_platform", lambda: [])
    monkeypatch.setattr(doctor, "check_mlx", lambda: pytest.fail("Metal probe ran"))
    monkeypatch.setattr(
        discovery, "model_type_name", lambda p: pytest.fail("model type probe ran")
    )
    r = runner.invoke(
        app, ["--json", "doctor", "--no-metal", "-m", str(p), "--port", "18999"]
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["ok"]


def test_service_json_lifecycle(tmp_path, monkeypatch):
    import subprocess

    from yunshu_engine import paths

    service = importlib.import_module("yunshu_cli.service")
    p = checkpoint(tmp_path / ".yunshu/models/org/test")
    loaded = False
    calls = []

    def launchctl(*args):
        nonlocal loaded
        calls.append(args)
        if args[0] == "print":
            return subprocess.CompletedProcess(
                args, 0 if loaded else 1, "state = running\npid = 123\n", ""
            )
        if args[0] == "bootstrap":
            loaded = True
        elif args[0] == "bootout":
            loaded = False
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(service, "_launchctl", launchctl)
    monkeypatch.setattr(service, "_healthy", lambda url: True)
    commands = [
        (["install", "-m", str(p), "--no-start"], "started", False),
        (["start"], "started", True),
        (["status"], "healthy", True),
        (["restart"], "restarted", True),
        (["stop"], "stopped", True),
        (["uninstall"], "removed", True),
    ]
    for args, key, expected in commands:
        r = runner.invoke(app, ["--json", "service", *args])
        assert r.exit_code == 0, (args, r.output)
        assert json.loads(r.stdout)[key] is expected
    assert p.exists()
    assert not paths.launch_agent_plist().exists()
    assert {args[0] for args in calls} >= {"print", "bootstrap", "kickstart", "bootout"}


def test_completion_protocol_lists_commands(monkeypatch):
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "_YUNSHU_COMPLETE": "complete_bash",
        "COMP_WORDS": "yunshu models ",
        "COMP_CWORD": "2",
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "python"),
    }
    r = subprocess.run(
        [sys.executable, "-m", "yunshu_cli"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r.returncode == 0, r.stderr
    assert "list" in r.stdout and "pull" in r.stdout and "show" in r.stdout


def test_json_flag_works_after_the_subcommand(tmp_path):
    from yunshu_cli import hoist_json

    assert hoist_json(["status", "--json"]) == ["--json", "status"]
    assert hoist_json(["cache", "gc", "--json", "--yes"]) == [
        "--json",
        "cache",
        "gc",
        "--yes",
    ]
    assert hoist_json(["--json", "status"]) == ["--json", "status"]
    assert hoist_json(["complete", "--", "--json"]) == ["complete", "--", "--json"]
    assert hoist_json(["status"]) == ["status"]


def test_trailing_json_flag_prints_json_end_to_end(tmp_path):
    import json
    import subprocess
    import sys

    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "YUNSHU_GATEWAY_URL": "http://127.0.0.1:9",
    }
    r = subprocess.run(
        [sys.executable, "-m", "yunshu_cli", "cache", "status", "--json"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert "caches" in json.loads(r.stdout)


def test_rm_of_an_unknown_model_is_a_failure_that_names_the_directory(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    r = runner.invoke(app, ["--json", "model", "rm", "nosuch", "--yes"])
    err = json.loads(r.stdout)
    assert r.exit_code == 1 and err["kind"] == "not_found"
    assert "yunshu model list" in err["error"] and ".yunshu" in err["error"]


@pytest.mark.parametrize(
    ("exc_name", "text", "expect"),
    [
        (
            "RepositoryNotFoundError",
            "401 Client Error. (Request ID: Root=1-x)\n\nRepository Not Found for url: ...",
            "not found on the Hugging Face Hub",
        ),
        ("GatedRepoError", "403 gated", "HF_TOKEN"),
        ("ConnectError", "[Errno 8] nodename nor servname", "unreachable"),
        ("OSError", "[Errno 28] No space left on device", "disk is full"),
        ("RuntimeError", "boom\nsecond line", "boom. Run the same command again"),
    ],
)
def test_pull_failure_is_one_readable_line(exc_name, text, expect):
    from yunshu_cli.model import _download_failure

    msg = _download_failure("org/name", type(exc_name, (Exception,), {})(text))
    assert expect in msg and "Request ID" not in msg and "\n" not in msg
    assert msg.startswith("Download of org/name failed:")


def test_models_alias_is_not_listed_twice_in_help():
    from tests.support.cli_text import plain

    out = plain(runner.invoke(app, ["--help"], terminal_width=120).output)
    rows = [
        l.split()[1] for l in out.splitlines() if l.startswith("│ ") and l.split()[1:]
    ]
    assert "model" in rows and "models" not in rows


def test_setup_next_steps_name_commands_that_exist():
    r = runner.invoke(app, ["--json", "setup"])
    steps = json.loads(r.stdout)["next_steps"]
    for step in steps:
        words = step.split()[1:3]
        assert words[0] != "models", step


def test_launch_and_chat_say_the_same_thing_when_nothing_listens(monkeypatch, tmp_path):
    import httpx

    monkeypatch.setenv("HOME", str(tmp_path))

    def refuse(*a, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refuse)
    r = runner.invoke(
        app, ["--json", "launch", "claude", "--dry-run", "--url", "http://127.0.0.1:9"]
    )
    assert r.exit_code == 1 and json.loads(r.stdout)["kind"] == "unreachable", r.output
    r = runner.invoke(app, ["chat", "--url", "http://127.0.0.1:9"])
    assert (
        r.exit_code == 1
        and "yunshu serve" in r.output
        and "--url" in " ".join(r.output.split())
    )


def test_importing_the_cli_does_not_load_the_http_client():
    # `yunshu --help` paid ~25 ms for httpx it never uses; commands import it when they send a request.
    import subprocess
    import sys

    code = "import sys, yunshu_cli; sys.exit(1 if 'httpx' in sys.modules else 0)"
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, "httpx imported at CLI import time"


def test_directory_as_input_file_is_a_usage_error_not_a_traceback(tmp_path):
    for cmd in (["transcribe", str(tmp_path)], ["ocr", str(tmp_path)]):
        r = runner.invoke(app, ["--json", *cmd])
        assert r.exit_code == 2 and "directory" in " ".join(r.output.split()), r.output


def test_output_in_a_missing_directory_is_refused_before_any_request(
    tmp_path, monkeypatch
):
    import httpx

    def boom(*a, **kw):
        raise AssertionError("a request was sent")

    monkeypatch.setattr(httpx, "post", boom)
    for cmd in (["speak", "hi"], ["image", "hi"]):
        r = runner.invoke(
            app, ["--json", *cmd, "--out", str(tmp_path / "no" / "x.bin")]
        )
        assert r.exit_code == 2 and "does not exist" in " ".join(r.output.split()), (
            r.output
        )


def test_output_flag_is_spelled_out_everywhere(tmp_path):
    r = runner.invoke(
        app,
        [
            "--json",
            "diagnose",
            "bundle",
            "--out",
            str(tmp_path / "b.json"),
            "--port",
            "9",
        ],
    )
    assert r.exit_code == 0, r.output
    assert (tmp_path / "b.json").exists()


def test_bench_latency_rejects_zero_requests():
    r = runner.invoke(app, ["--json", "bench", "latency", "--requests", "0"])
    assert r.exit_code == 2


@pytest.mark.parametrize(
    "bad", ["nonsense", "localhost:8000", "ftp://x", "http://localhost:abc"]
)
def test_a_url_that_is_not_an_address_is_a_usage_error(bad):
    for cmd in (
        ["status"],
        ["tokenize", "hi"],
        ["launch", "claude", "--dry-run"],
        ["bench", "latency"],
    ):
        r = runner.invoke(app, ["--json", *cmd, "--url", bad])
        assert r.exit_code == 2, (cmd, r.output)
        assert "not a server address" in json.loads(r.stdout)["error"], (cmd, r.output)


@pytest.mark.parametrize("name_length", range(1, 120, 9))
def test_error_text_does_not_depend_on_the_length_of_the_path_it_names(
    tmp_path, monkeypatch, name_length
):
    """The terminal-wrap flake (D8): a path of the wrong length put a line break inside 'does not exist' of Rich's error box. Whatever the length, the message is on one line."""
    import httpx

    monkeypatch.setattr(
        httpx,
        "post",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("a request was sent")),
    )
    r = runner.invoke(
        app,
        [
            "--json",
            "speak",
            "hi",
            "--out",
            str(tmp_path / ("d" * name_length) / "x.bin"),
        ],
    )
    assert r.exit_code == 2 and "does not exist" in r.output, r.output


@pytest.mark.parametrize("flag", ["2", "0"])
def test_serve_refuses_more_than_one_worker(flag):  # B-094
    r = runner.invoke(app, ["serve", "-m", "x", "--workers", flag])
    assert r.exit_code == 2 and "copy of the model" in " ".join(r.output.split())


def test_every_command_an_error_hint_names_exists():  # B-085
    import re

    from yunshu_gateway import error_hints

    for _, _, hint in error_hints._RULES:
        for command in re.findall(r"`(yunshu [a-z][a-z -]*)", hint):
            words = command.split()[1:]
            r = runner.invoke(app, [*words, "--help"])
            assert r.exit_code == 0, (command, r.output)
