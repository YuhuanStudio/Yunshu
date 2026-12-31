"""Doctor checks of the running pieces: port, settings, code execution, API features, service."""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import sys
from pathlib import Path

from yunshu_engine import paths, settings, stop_budget

from .common import Check


def check_port(host: str, port: int) -> Check:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "localhost") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        in_use = s.connect_ex((probe_host, port)) == 0
    if not in_use:
        return Check("port", "ok", f"{host}:{port} is free")
    if _is_yunshu(probe_host, port):
        return Check("port", "ok", f"Yunshu is already running on {probe_host}:{port}")
    return Check(
        "port",
        "warn",
        f"{probe_host}:{port} is used by another program",
        f"Start Yunshu on another port: `yunshu serve --port {port + 1}`.",
    )


def _is_yunshu(host: str, port: int) -> bool:
    with contextlib.suppress(Exception):
        import httpx

        r = httpx.get(f"http://{host}:{port}/version", timeout=1)
        return r.status_code == 200 and r.json().get("service") == "yunshu"
    return False


def check_settings() -> list[Check]:
    try:
        warnings = settings.validate(warn=False)
    except settings.SettingError as exc:
        return [
            Check(
                "settings",
                "fail",
                str(exc),
                "Fix the value (see `yunshu config` and the Configuration page of the documents in the console).",
            )
        ]
    if warnings:
        return [
            Check("settings", "warn", w, "See `yunshu config --all`.") for w in warnings
        ]
    return [Check("settings", "ok", "all YUNSHU_* values parse")]


def check_code_execution() -> Check:
    """Code execution server tools: setting, Node and srt versions, and a one-command self-test."""
    on = bool(settings.get("YUNSHU_CODE_EXECUTION"))
    fix = "npm install -g @anthropic-ai/sandbox-runtime (needs Node >= 22.12), then restart."
    from yunshu_gateway.sandbox.srt import build_settings, find_srt

    info = find_srt()
    if info is None or info.problem:
        why = "srt not installed" if info is None else info.problem
        return Check(
            "code execution",
            "fail" if on else "ok",
            f"enabled but {why}: requests get 503" if on else f"off ({why})",
            fix if on else "Optional: " + fix,
        )
    import json
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ys-doctor-", dir="/tmp") as d:
        sp = Path(d) / "s.json"
        sp.write_text(json.dumps(build_settings(Path(d) / "c")))
        try:
            p = subprocess.run(
                # the sandbox's Python is what code_interpreter and the REPL run
                info.argv(
                    sp,
                    [
                        os.path.join(sys.base_prefix, "bin", "python3"),
                        "-c",
                        "print(40 + 2)",
                    ],
                ),
                capture_output=True,
                text=True,
                timeout=30,
                cwd=d,  # the caller's directory may be one the sandbox hides (python reads it)
                env={"PATH": "/usr/bin:/bin", "TMPDIR": "/tmp/"},
            )
            ok = p.returncode == 0 and p.stdout.strip() == "42"
            detail = p.stderr.strip()[:120] or "python3 did not run in the sandbox"
        except (OSError, subprocess.SubprocessError) as e:
            ok, detail = False, str(e)
    state = "on" if on else "off"
    if not ok:
        return Check(
            "code execution",
            "fail" if on else "warn",
            f"{state}; srt {info.version} self-test failed: {detail}",
            "Check that /usr/bin/sandbox-exec works for this user.",
        )
    return Check(
        "code execution", "ok", f"{state}; srt {info.version} self-test passed"
    )


def check_api_features(host: str) -> list[Check]:
    """State of the API features that depend on configuration."""
    out = []
    token = settings.get("YUNSHU_AUTH_TOKEN")
    disabled = settings.get_bool("YUNSHU_AUTH_DISABLED")
    exposed = host not in ("127.0.0.1", "localhost", "::1")
    if exposed and not token:
        out.append(
            Check(
                "auth",
                "warn",
                f"serving on {host} with no YUNSHU_AUTH_TOKEN: inference is open to "
                "the network",
                "Set YUNSHU_AUTH_TOKEN, or bind 127.0.0.1.",
            )
        )
    elif disabled:
        out.append(
            Check(
                "auth",
                "warn",
                "YUNSHU_AUTH_DISABLED is on: operational endpoints are open",
                "Unset it, or set YUNSHU_AUTH_TOKEN.",
            )
        )
    else:
        out.append(Check("auth", "ok", "token set" if token else "local, open"))
    from yunshu_gateway.local_operator import owner_rule

    out.append(Check("owner", "ok", owner_rule().removeprefix("Owner: ")))
    provider = settings.get("YUNSHU_WEB_SEARCH_PROVIDER")
    fetch = settings.get_bool("YUNSHU_WEB_FETCH")
    out.append(
        Check(
            "server tools",
            "ok",
            f"web_search provider={provider}, web_fetch={'on' if fetch else 'off'}",
        )
    )
    return out


def check_service() -> Check:
    plist = paths.launch_agent_plist()
    stale = [
        why
        for dest in (plist, paths.console_launch_agent_plist())
        if (why := stop_budget.stale_exit_timeout(dest))
    ]
    if stale:
        return Check("service", "warn", " ".join(stale), "yunshu service install")
    if plist.exists():
        return Check("service", "ok", f"launchd agent installed ({plist})")
    return Check(
        "service",
        "ok",
        "not installed (optional: `yunshu service install` runs Yunshu at login)",
    )
