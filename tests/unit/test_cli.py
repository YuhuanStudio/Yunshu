"""Tests for the Yunshu CLI — subcommand groups, the agent-facing inference commands,
and the global --json contract (machine-readable stdout + exit codes)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

from typer.testing import CliRunner

from yunshu_cli import app

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(s: str) -> str:
    """Strip ANSI escape codes — rich may colour option names on CI."""
    return _ANSI.sub("", s)


class TestCLIRegistration:
    def test_app_exists(self):
        assert app is not None

    def test_subcommands_registered(self):
        result = runner.invoke(app, ["--help"])
        expected = [
            "serve",
            "chat",
            "model",
            "status",
            "launch",
            "eval",
            "bench",
            "diagnose",
        ]
        for cmd in expected:
            assert cmd in _plain(result.output), f"Missing: {cmd}"

    def test_inference_commands_registered(self):
        """The agent-facing single-shot inference commands must be top-level."""
        result = runner.invoke(app, ["--help"])
        out = _plain(result.output)
        for cmd in (
            "complete",
            "embed",
            "tokenize",
            "detokenize",
            "rerank",
            "classify",
            "score",
            "transcribe",
            "speak",
            "ocr",
            "image",
            "image-edit",
            "image-variations",
            "voices",
            "cancel",
        ):
            assert cmd in out, f"Missing inference command: {cmd}"

    def test_serve_command_options(self):
        import inspect

        from yunshu_cli.serve import serve

        sig = inspect.signature(serve)
        param_names = list(sig.parameters.keys())
        assert "model" in param_names
        assert "host" in param_names
        assert "port" in param_names

    def test_model_command_options(self):
        from yunshu_cli.model import model_app

        commands = [cmd.name for cmd in model_app.registered_commands]
        assert "list" in commands
        assert "download" in commands
        assert "info" in commands
        assert "benchmark" in commands
        assert "load" in commands
        assert "unload" in commands

    def test_bench_command_options(self):
        from yunshu_cli.benchmark import bench_app

        commands = [cmd.name for cmd in bench_app.registered_commands]
        assert "roofline" in commands
        assert "latency" in commands
        assert "throughput" in commands
        assert "memory" in commands
        # no second serving path: latency / throughput hit the server
        assert "inference" not in commands

    def test_diagnose_command_options(self):
        from yunshu_cli.diagnose import diagnose_app

        commands = [cmd.name for cmd in diagnose_app.registered_commands]
        assert "system" in commands
        assert "gpu" in commands
        assert "server" in commands


class TestCLIChat:
    def test_chat_help(self):
        result = runner.invoke(app, ["chat", "--help"])
        assert result.exit_code == 0
        assert "--model" in _plain(result.output)
        assert "--temperature" in _plain(result.output)
        assert "--thinking" in _plain(result.output)
        assert "--system" in _plain(result.output)


class TestCLIStatus:
    def test_status_help(self):
        result = runner.invoke(app, ["status", "--help"])
        assert result.exit_code == 0
        assert "--url" in _plain(result.output)


class TestCLILaunch:
    def test_launch_list(self):
        result = runner.invoke(app, ["launch", "list"])
        assert result.exit_code == 0
        assert "Codex" in _plain(result.output)
        assert "OpenCode" in _plain(result.output)
        assert "Pi" in _plain(result.output)

    def test_launch_unknown_tool(self):
        result = runner.invoke(app, ["launch", "nonexistent"])
        assert result.exit_code == 1


class TestCLIEval:
    def test_eval_list(self):
        result = runner.invoke(app, ["eval", "list"])
        assert result.exit_code == 0
        assert "mmlu" in _plain(result.output).lower()
        assert "gsm8k" in _plain(result.output).lower()
        assert "humaneval" in _plain(result.output).lower()
        assert "truthfulqa" in _plain(result.output).lower()
        assert "hellaswag" in _plain(result.output).lower()

    def test_eval_all_help(self):
        result = runner.invoke(app, ["eval", "all", "--help"])
        assert result.exit_code == 0
        assert "--model" in _plain(result.output)
        assert "--sample" in _plain(result.output)


class TestCLIModel:
    def test_model_list_no_dir(self):
        result = runner.invoke(app, ["model", "list", "--dir", "/nonexistent"])
        assert result.exit_code == 0

    def test_model_info_not_found(self):
        result = runner.invoke(app, ["model", "info", "nonexistent-model-xyz"])
        assert result.exit_code == 1


class TestCLIJson:
    """The global --json contract: pure JSON on stdout + meaningful exit codes.

    Run as a subprocess (real `main()` entry point) because --json globally swaps
    sys.stdout, which would leak across in-process CliRunner tests.
    """

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "yunshu_cli", "--json", *args],
            capture_output=True,
            text=True,
        )

    def test_json_success_is_pure_json(self):
        # A no-server command with an empty result still emits parseable JSON, exit 0.
        r = self._run("model", "list", "--dir", "/nonexistent/xyz", "--no-hf-cache")
        assert r.returncode == 0
        assert json.loads(r.stdout)["models"] == []

    def test_json_missing_arg_is_json_error(self):
        # Click usage errors (missing required arg) become a JSON error, exit 2.
        r = self._run("complete")
        assert r.returncode == 2
        assert "error" in json.loads(r.stdout)

    def test_json_connect_error_exits_1(self):
        # A valid command line that cannot reach the server is a failure (1); exit 2 is for usage errors.
        # Scripts tell "no server" from other failures by the JSON "kind".
        r = self._run("status", "--url", "http://localhost:9/x")
        assert r.returncode == 1
        err = json.loads(r.stdout)
        assert err["kind"] == "unreachable" and "error" in err

    def test_a_local_proxy_never_turns_a_down_gateway_into_unhealthy(self):
        # Root cause of the M3 flake: a system/env HTTP proxy answers 503 for a closed localhost port; httpx used it for loopback and `status`
        # exited 0 with healthy=false. Loopback bypasses the proxy, so it is a connect failure, exit 1.
        import http.server
        import socket
        import threading

        class Proxy(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(503)
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Proxy)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with socket.socket() as sk:  # a port that is closed: bound once, then released
            sk.bind(("127.0.0.1", 0))
            closed = sk.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()} | {
            "HTTP_PROXY": f"http://127.0.0.1:{srv.server_address[1]}"
        }
        try:
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "yunshu_cli",
                    "--json",
                    "status",
                    "--url",
                    f"http://localhost:{closed}",
                ],
                capture_output=True,
                text=True,
                env=env,
            )
        finally:
            srv.shutdown()
        assert r.returncode == 1, r.stdout
        assert "error" in json.loads(r.stdout)

    def test_json_bad_dtype_is_error_exit_1(self):
        r = self._run("bench", "roofline", "--dtype", "bogus", "--steps", "1")
        assert r.returncode == 1
        assert "error" in json.loads(r.stdout)
