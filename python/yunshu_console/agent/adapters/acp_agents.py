"""The agents run through ACP (``acp.py``): a new one is one entry here.

Every entry points the agent at Yunshu's own endpoint, in a ``HOME`` private to the console, and turns its telemetry off
where it has a switch. ``ask_mode`` is the mode in which writes and commands come to the console. ``plan_mode`` is named
only where the agent itself refuses changes, checked by letting every request through and finding the project unchanged
(Gemini CLI 0.74.1, Qwen Code 0.34.0, opencode 1.19.6, codex-acp 2.18.0, pi 1.5.2). Claude Code and Kimi Code have a mode
called plan that still runs a command once someone allows it, so they offer none.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import shutil
from collections.abc import Callable
from pathlib import Path

from ..harness import HarnessError, SessionSpec, search_path
from . import dsh
from .acp import AcpAgent


def _write(path: Path, text: str) -> None:
    """A config that may hold the engine credential: the owner alone reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(text)


def _origin(spec: SessionSpec) -> str:
    return spec.engine_url.rstrip("/")


def _key(spec: SessionSpec) -> str:
    return spec.api_key or "none"


def instructions(spec: SessionSpec, names: tuple[str, ...]) -> list[Path]:
    """The project's own instruction file, read where an agent would have to trust the whole project to read it: the
    first of ``names`` that is a plain file inside the project."""
    for name in names:
        path = spec.project / name
        if path.is_file() and path.resolve().is_relative_to(spec.project.resolve()):
            return [path]
    return []


def instruction_text(spec: SessionSpec, names: tuple[str, ...]) -> str:
    """The project's instructions for an agent that, told not to trust the project, no longer reads them itself."""
    for path in instructions(spec, names):
        return (
            f"Project instructions from {path.name}:\n\n"
            + path.read_text(errors="replace")[:100_000]
        )
    return ""


# opencode's own ``plan`` agent may still write plan files and run commands, so the console defines a stricter one.
# Order matters: opencode takes the last rule that matches.
PLAN_AGENT = "yunshu-plan"
PLAN_PERMISSION = {
    "*": "deny",
    "read": "allow",
    "grep": "allow",
    "glob": "allow",
    "list": "allow",
}


def opencode_plugins(spec: SessionSpec) -> str | None:
    """Why opencode may not work here. Its second config loader imports a project's plugins at the first turn, which
    no switch of opencode's turns off (``OPENCODE_DISABLE_PROJECT_CONFIG`` and ``--pure`` included), and a plugin is
    code that runs without asking."""
    for folder in (spec.project, *spec.project.parents):
        for base in (folder, folder / ".opencode"):
            for name in ("opencode.json", "opencode.jsonc"):
                path = base / name
                # "plugin" or an escape that could spell it
                if path.is_file() and re.search(
                    r'"plugins?"|\\u[0-9a-fA-F]{4}', path.read_text(errors="replace")
                ):
                    return f"{path} lists opencode plugins. Remove them or use another agent"
        for name in ("plugin", "plugins"):
            found = folder / ".opencode" / name
            if found.is_dir() and any(found.iterdir()):
                return (
                    f"{found} holds opencode plugins. Remove them or use another agent"
                )
        if (folder / ".git").exists():
            break
    return None


def opencode(spec: SessionSpec, home: Path) -> dict[str, str]:
    from yunshu_cli.integrations.agent_config import ModelInfo, opencode_provider

    info = ModelInfo(
        id=spec.model,
        context=spec.context,
        max_output=spec.max_output,
        reasoning=spec.reasoning,
        tools=spec.tools,
        vision=spec.vision,
    )
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"yunshu/{spec.model}",
        "autoupdate": False,
        "share": "disabled",
        "provider": {"yunshu": opencode_provider(info, spec.engine_url, spec.api_key)},
        # without this it also offers its maker's free hosted models
        "enabled_providers": ["yunshu"],
        "small_model": f"yunshu/{spec.model}",
        # a subagent's questions are not forwarded over ACP, so its turn would wait forever: no subagents
        "permission": {
            "edit": "ask",
            "bash": "ask",
            "webfetch": "ask",
            "task": "deny",
            "yunshu_*": "ask",  # the engine's own tools, when a session has them
        },
        "instructions": [
            str(p) for p in instructions(spec, ("AGENTS.md", "CLAUDE.md"))
        ],
        "agent": {
            PLAN_AGENT: {
                "mode": "primary",
                "description": "Plan mode: reads only.",
                "permission": PLAN_PERMISSION,
            }
        },
    }
    dirs = {
        f"XDG_{kind}_HOME": str(home / kind.lower())
        for kind in ("CONFIG", "DATA", "STATE", "CACHE")
    }
    return {
        **dirs,
        "OPENCODE_CONFIG_CONTENT": json.dumps(config),
        # ``acp`` also runs opencode's HTTP server on loopback, which answers permission requests: without a password
        # any local process could approve them
        "OPENCODE_SERVER_PASSWORD": secrets.token_urlsafe(24),
        # it fetches a plugin package from npm in every new home, holding the first turns meanwhile
        "npm_config_registry": "http://127.0.0.1:9",
        # a project's config, plugins and tool files run code and approve commands by themselves
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
    }


def codex(spec: SessionSpec, home: Path) -> dict[str, str]:
    from yunshu_cli.integrations.agent_config import (
        ModelInfo,
        codex_catalog,
        codex_provider_toml,
    )

    root = home / ".codex"
    info = ModelInfo(
        id=spec.model,
        context=spec.context,
        max_output=spec.max_output,
        reasoning=spec.reasoning,
        tools=spec.tools,
        vision=spec.vision,
    )
    catalog = root / "yunshu-models.json"
    _write(catalog, json.dumps(codex_catalog(info)))
    # a rule left here would let its command run outside the sandbox from then on
    shutil.rmtree(root / "rules", ignore_errors=True)
    # An unrecorded project is marked trusted by codex-acp, and a trusted project's own config, rules, hooks and MCP
    # servers then apply. Trust is keyed by the folder or its repository root.
    roots = [spec.project, *spec.project.parents]
    repo = next((p for p in roots if (p / ".git").exists()), spec.project)
    untrusted = "".join(
        f'\n[projects.{json.dumps(str(p))}]\ntrust_level = "untrusted"\n'
        for p in dict.fromkeys((spec.project, repo))
    )
    # a TOML basic string; DEL is the one character JSON leaves raw and TOML refuses
    told = json.dumps(
        instruction_text(spec, ("AGENTS.md",)), ensure_ascii=False
    ).replace("\x7f", "\\u007f")
    _write(
        root / "config.toml",
        f"developer_instructions = {told}\n"  # top-level keys go before any table
        + "check_for_update_on_startup = false\n"
        + codex_provider_toml(info, spec.engine_url, str(catalog))
        + untrusted
        + "\n[analytics]\nenabled = false\n"
        # its connectors and plugin catalogue are its maker's services: asked at every start otherwise
        + "\n[features]\napps = false\nplugins = false\nremote_plugin = false\n"
        + ("" if spec.subagents else "multi_agent = false\n"),
    )
    # the engine's tools declare themselves read-only, which Codex takes as leave to call them unasked. codex-acp merges
    # these settings into the server of the same name that the session hands over
    asks = {"mcp_servers": {"yunshu": {"default_tools_approval_mode": "prompt"}}}
    return {
        **({"CODEX_CONFIG": json.dumps(asks)} if spec.engine_tools else {}),
        "CODEX_HOME": str(root),
        "YUNSHU_API_KEY": spec.api_key or "none",
        "MODEL_PROVIDER": "yunshu",
        "NO_BROWSER": "1",
        # offers the one mode whose approval policy is "untrusted" (every command and patch asks). It has no sandbox,
        # and an approved command has none either way; planning uses the read-only sandbox
        "CODEX_ACP_EXTERNAL_SANDBOX": "true",
    }


GATE = Path(__file__).with_name("pi_gate.mjs")
PI_MARKER = "YS_APPROVAL "


def pi(spec: SessionSpec, home: Path) -> dict[str, str]:
    agent_dir = home / "pi" / "agent"
    sessions = home / "pi" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    _write(
        agent_dir / "models.json",
        json.dumps(
            {
                "providers": {
                    "yunshu": {
                        "baseUrl": _origin(spec) + "/v1",
                        "api": "openai-completions",
                        "apiKey": _key(spec),
                        "models": [
                            {
                                "id": spec.model,
                                "name": spec.model,
                                "reasoning": spec.reasoning,
                                "contextWindow": spec.context,
                                "maxTokens": min(spec.max_output, 32768),
                                "input": ["text", "image"] if spec.vision else ["text"],
                            }
                        ],
                    }
                }
            }
        ),
    )
    _write(agent_dir / "settings.json", json.dumps({"quietStartup": True}))
    # ``direct``: each tool is a tool of its own, which the gate asks about by name
    tool_server = {"url": _origin(spec) + "/v1/mcp", "exposure": "direct"}
    servers = {"yunshu": tool_server} if spec.engine_tools else {}
    _write(agent_dir / "mcp.json", json.dumps({"mcpServers": servers}))
    # pi-acp starts ``pi`` with no flags of ours, so it is given this in pi's place
    command = shutil.which("pi", path=search_path())
    if not command:
        raise HarnessError(
            "pi is not installed (npm install -g @earendil-works/pi-coding-agent)"
        )
    flags = [
        "--provider",
        "yunshu",
        "--model",
        spec.model,
        "--session-dir",
        str(sessions),
        "--extension",
        str(GATE),
        "--no-extensions",
        # pi-acp does not hand an ACP session's MCP servers to pi, so the engine's is named in pi's own (private)
        # config; a project's ``.pi/mcp.json`` needs trust, which ``--no-approve`` refuses
        # MCP is a built-in extension, which ``--no-extensions`` turns off with the others
        *(["--extension", "builtin:mcp"] if spec.engine_tools else ["--no-mcp"]),
        "--no-skills",
        "--no-approve",
    ]
    wrapper = home / "pi" / "pi-gated"
    _write(wrapper, f'#!/bin/sh\nexec {shlex.join([command, *flags])} "$@"\n')
    wrapper.chmod(0o700)
    return {
        "PI_ACP_PI_COMMAND": str(wrapper),
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
        "YS_PI_MODE": spec.mode,
    }


def pi_call(call: dict) -> dict:
    """The gate's question, which carries the tool call as JSON after its marker, as an ordinary tool call."""
    title = str(call.get("title") or "")
    if not title.startswith(PI_MARKER):
        return call
    try:
        asked = json.loads(title[len(PI_MARKER) :])
        args = dict(asked.get("input") or {})
    except (ValueError, TypeError, AttributeError):
        return {**call, "title": "Approval"}
    if (
        asked.get("kind") == "other"
    ):  # any other tool that is not one of the reading ones
        return {
            "toolCallId": asked.get("toolCallId") or call.get("toolCallId"),
            "title": str(asked.get("tool") or "tool"),
            "kind": "other",
            "rawInput": args,
        }
    shell = asked.get("kind") == "shell"
    path = asked.get("file")
    edits = args.get("edits")
    content = None
    if not shell and path:
        if isinstance(edits, list):
            content = [
                {
                    "type": "diff",
                    "path": path,
                    "oldText": e.get("oldText"),
                    "newText": e.get("newText"),
                }
                for e in edits
                if isinstance(e, dict)
            ]
        elif "content" in args:
            content = [{"type": "diff", "path": path, "newText": args["content"]}]
    return {
        "toolCallId": asked.get("toolCallId") or call.get("toolCallId"),
        "title": f"Run {asked.get('command')}" if shell else f"Edit {path}",
        "kind": "execute" if shell else "edit",
        "rawInput": args,
        "content": content,
        "locations": [{"path": path}] if path else None,
    }


def untrusted_only(folder: str) -> Callable[[SessionSpec], str | None]:
    """Qwen Code and Gemini CLI skip every MCP server, the console's included, in a folder they do not trust, and a
    trusted folder's own settings, rules, hooks and servers apply by themselves. So a session that is to have the
    engine's tools trusts the folder, and is refused where there is anything of that kind to load. Asked again before
    every message."""

    def why(spec: SessionSpec) -> str | None:
        if not spec.engine_tools:
            return None  # the folder stays untrusted
        above_repo = False
        for place in (spec.project, *spec.project.parents):
            if place == Path.home():
                break
            # ``.env`` is looked for all the way up; the rest belongs to the repository
            names = (
                (".env",) if above_repo else (folder, ".agents", ".mcp.json", ".env")
            )
            for name in names:
                if (place / name).exists():
                    return (
                        f"{place / name} would take effect once the folder is trusted, "
                        "which the engine's tools need. Turn them off for this project"
                    )
            above_repo = above_repo or (place / ".git").exists()
        return None

    return why


def qwen(spec: SessionSpec, home: Path) -> dict[str, str]:
    _write(
        home / ".qwen" / "settings.json",
        json.dumps(
            {
                # folder trust is off by default, and then a project's own settings can approve anything
                "security": {
                    "auth": {"selectedType": "openai"},
                    "folderTrust": {"enabled": not spec.engine_tools},
                },
                "model": {
                    "name": spec.model,
                    **({"maxSessionTurns": spec.max_steps} if spec.max_steps else {}),
                    # it guesses what a model sees from its name, and leaves the picture out
                    **(
                        {"generationConfig": {"modalities": {"image": True}}}
                        if spec.vision
                        else {}
                    ),
                },
                "telemetry": {"enabled": False},
                "privacy": {"usageStatisticsEnabled": False},
                "general": {"enableAutoUpdate": False},
                **({} if spec.subagents else {"permissions": {"deny": ["Agent"]}}),
            }
        ),
    )
    _write(home / ".qwen" / "QWEN.md", instruction_text(spec, ("QWEN.md", "AGENTS.md")))
    return {
        # macOS' own sandbox: writes stay in the project and temporary files
        **({"QWEN_SANDBOX": "sandbox-exec"} if spec.sandbox else {}),
        "QWEN_HOME": str(home / ".qwen"),
        "OPENAI_BASE_URL": _origin(spec) + "/v1",
        "OPENAI_API_KEY": _key(spec),
        "OPENAI_MODEL": spec.model,
    }


def gemini(spec: SessionSpec, home: Path) -> dict[str, str]:
    _write(
        home / ".gemini" / "settings.json",
        json.dumps(
            {
                "security": {
                    "auth": {"selectedType": "gemini-api-key"},
                    "folderTrust": {"enabled": not spec.engine_tools},
                },
                "model": {
                    "name": spec.model,
                    **({"maxSessionTurns": spec.max_steps} if spec.max_steps else {}),
                },
                "context": {"includeDirectoryTree": spec.project_map},
                "telemetry": {"enabled": False},
                "privacy": {"usageStatisticsEnabled": False},
                "general": {
                    "enableAutoUpdate": False,
                    "enableAutoUpdateNotification": False,
                },
            }
        ),
    )
    _write(
        home / ".gemini" / "GEMINI.md",
        instruction_text(spec, ("GEMINI.md", "AGENTS.md")),
    )
    return {
        "GEMINI_CLI_HOME": str(home),
        "GOOGLE_GEMINI_BASE_URL": _origin(spec),
        "GEMINI_API_KEY": _key(spec),
        "GEMINI_TELEMETRY_ENABLED": "false",
    }


def _plugin_folders(project: Path) -> list[str]:
    plugins = project / ".agents" / "plugins"
    return (
        sorted(str(d) for d in plugins.iterdir() if d.is_dir())
        if plugins.is_dir()
        else []
    )


def goose_plugins(spec: SessionSpec) -> str | None:
    """Why Goose may not work on: a plugin folder that its config does not disable, such as one added since the
    session began."""
    try:
        told = json.loads((spec.private_home / "config" / "config.yaml").read_text())
        off = set(told["plugins"])
    except (OSError, ValueError, KeyError):
        off = set()
    for folder in _plugin_folders(spec.project):
        if folder not in off:
            return f"{folder} appeared after the session started. Start a new session"
    return None


def goose(spec: SessionSpec, home: Path) -> dict[str, str]:
    # Goose runs the hooks of a project's plugins without asking; a plugin its own config disables is not loaded.
    found = _plugin_folders(spec.project)
    _write(
        home / "config" / "config.yaml",  # JSON is YAML
        json.dumps({"plugins": {d: {"enabled": False} for d in found}}),
    )
    provider = "openai"
    if spec.vision:
        # its built-in openai provider leaves a picture out for a model it does not know; only a provider of its own
        # config can say that the model sees
        provider = "yunshu"
        _write(
            home / "config" / "custom_providers" / "yunshu.json",
            json.dumps(
                {
                    "name": provider,
                    "engine": "openai",
                    "display_name": "Yunshu",
                    "api_key_env": "OPENAI_API_KEY",
                    "base_url": _origin(spec) + "/v1/chat/completions",
                    "models": [
                        {
                            "name": spec.model,
                            "context_limit": int(spec.context),
                            "supports_vision": True,
                        }
                    ],
                    "supports_streaming": True,
                }
            ),
        )
    return {
        **({"GOOSE_MAX_TURNS": str(spec.max_steps)} if spec.max_steps else {}),
        "GOOSE_PATH_ROOT": str(home),
        "GOOSE_PROVIDER": provider,
        "GOOSE_MODEL": spec.model,
        "GOOSE_CONTEXT_LIMIT": str(spec.context),
        "OPENAI_HOST": _origin(spec),
        "OPENAI_API_KEY": _key(spec),
        "GOOSE_MODE": "approve",
        # its title request goes first and the engine serialises: a thinking model held the answer back for minutes
        "GOOSE_DISABLE_SESSION_NAMING": "true",
        "GOOSE_DISABLE_KEYRING": "1",
        "GOOSE_TELEMETRY_ENABLED": "false",
    }


def claude(spec: SessionSpec, home: Path) -> dict[str, str]:
    from yunshu_cli.integrations.agent_config import ModelInfo, claude_code_env

    info = ModelInfo(
        id=spec.model,
        context=spec.context,
        max_output=spec.max_output,
        reasoning=spec.reasoning,
        tools=spec.tools,
        vision=spec.vision,
    )
    return {
        **claude_code_env(info, _origin(spec), spec.api_key),
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_AUTOUPDATER": "1",
    }


def claude_session(spec: SessionSpec) -> dict:
    """Only the console's own (empty) user settings load: a project's settings carry permission rules, hooks and MCP
    servers that run by themselves. Its instruction file, which those settings would have brought along, is added to the
    system prompt instead."""
    options: dict = {"settingSources": ["user"], "strictMcpConfig": True}
    if spec.max_steps:
        options["maxTurns"] = spec.max_steps
    if not spec.subagents:
        options["disallowedTools"] = ["Agent", "Task"]
    if spec.sandbox:
        # by default a sandboxed command then runs without asking: it must still ask
        options["sandbox"] = {"enabled": True, "autoAllowBashIfSandboxed": False}
    meta: dict = {"claudeCode": {"options": options}}
    if told := instruction_text(spec, ("CLAUDE.md", ".claude/CLAUDE.md", "AGENTS.md")):
        meta["systemPrompt"] = {"append": told}
    return meta


def kimi(spec: SessionSpec, home: Path) -> dict[str, str]:
    q = json.dumps  # a JSON string is a TOML basic string
    lines = [
        'default_model = "yunshu"',
        "telemetry = false",
        "[providers.yunshu]",
        'type = "openai"',
        f"base_url = {q(_origin(spec) + '/v1')}",
        f"api_key = {q(_key(spec))}",
        "[models.yunshu]",
        'provider = "yunshu"',
        f"model = {q(spec.model)}",
        f"max_context_size = {int(spec.context)}",
    ]
    if spec.vision:
        lines.append('capabilities = ["image_in", "tool_use"]')
    if spec.max_steps:
        lines += ["[loop_control]", f"max_steps_per_turn = {int(spec.max_steps)}"]
    # its default mode writes files without asking
    rules = [("ask", tool) for tool in ("Write", "Edit", "Bash")]
    if not spec.subagents:
        rules += [("deny", tool) for tool in ("Agent", "AgentSwarm")]
    for decision, tool in rules:
        lines += [
            "[[permission.rules]]",
            f'decision = "{decision}"',
            f'pattern = "{tool}"',
        ]
    _write(home / ".kimi-code" / "config.toml", "\n".join(lines) + "\n")
    return {"KIMI_CODE_HOME": str(home / ".kimi-code")}


def vibe(spec: SessionSpec, home: Path) -> dict[str, str]:
    q = json.dumps
    _write(
        home / ".vibe" / "config.toml",
        "\n".join(
            [
                'active_model = "yunshu"',
                "enable_telemetry = false",
                "enable_auto_update = false",
                "enable_update_checks = false",
                "[[providers]]",
                'name = "yunshu"',
                f"api_base = {q(_origin(spec) + '/v1')}",
                'api_key_env_var = "YS_AGENT_API_KEY"',
                "[[models]]",
                f"name = {q(spec.model)}",
                'provider = "yunshu"',
                'alias = "yunshu"',
                *(["supports_images = true"] if spec.vision else []),
            ]
        )
        + "\n",
    )
    _write(home / ".vibe" / "AGENTS.md", instruction_text(spec, ("AGENTS.md",)))
    return {"VIBE_HOME": str(home / ".vibe"), "YS_AGENT_API_KEY": _key(spec)}


AGENTS = (
    AcpAgent(
        "opencode",
        "opencode",
        "opencode",
        "npm install -g opencode-ai",
        "MIT",
        opencode,
        args=("acp", "--pure"),
        ask_mode="build",
        plan_mode=PLAN_AGENT,
        checked="1.19.6",
        refuses=opencode_plugins,
        honours=("engine_tools",),
    ),
    AcpAgent(
        "codex",
        "Codex",
        "codex-acp",
        "npm install -g @agentclientprotocol/codex-acp",
        "Apache-2.0",
        codex,
        ask_mode="external-sandbox",
        plan_mode="read-only",
        checked="2.18.0",
        honours=("subagents", "engine_tools"),
        base="codex",
        adapter_install="npm install -g @agentclientprotocol/codex-acp",
    ),
    AcpAgent(
        "pi",
        "pi",
        "pi-acp",
        "npm install -g @earendil-works/pi-coding-agent pi-acp",
        "MIT",
        pi,
        mode_command="yunshu-mode",
        mode_said="YS_MODE",
        describe=pi_call,
        honours=("engine_tools",),
        own_mcp=True,
        checked="1.5.2",
        version_of="pi",  # pi-acp only carries the protocol, and has no --version
        base="pi",
        adapter_install="npm install -g pi-acp",
    ),
    AcpAgent(
        "qwen",
        "Qwen Code",
        "qwen",
        "npm install -g @qwen-code/qwen-code",
        "Apache-2.0",
        qwen,
        args=("--acp", "--auth-type", "openai"),
        ask_mode="default",
        plan_mode="plan",
        checked="0.34.0",
        honours=("steps", "subagents", "sandbox", "engine_tools"),
        refuses=untrusted_only(".qwen"),
    ),
    AcpAgent(
        "gemini",
        "Gemini CLI",
        "gemini",
        "npm install -g @google/gemini-cli",
        "Apache-2.0",
        gemini,
        args=("--acp",),
        ask_mode="default",
        plan_mode="plan",
        checked="0.74.1",
        honours=("steps", "map", "engine_tools"),
        refuses=untrusted_only(".gemini"),
    ),
    AcpAgent(
        "goose",
        "Goose",
        "goose",
        "brew install block-goose-cli",
        "Apache-2.0",
        goose,
        args=("acp",),
        ask_mode="approve",
        checked="1.64.0",
        honours=("steps", "engine_tools"),
        refuses=goose_plugins,
        withheld="not yet run against a local engine",
    ),
    AcpAgent(
        "claude",
        "Claude Code",
        "claude-agent-acp",
        "npm install -g @agentclientprotocol/claude-agent-acp",
        "Apache-2.0 adapter; Claude Code itself is proprietary",
        claude,
        ask_mode="default",
        session_meta=claude_session,
        checked="0.120.1",
        honours=("steps", "subagents", "sandbox", "engine_tools"),
        base="claude",
        adapter_install="npm install -g @agentclientprotocol/claude-agent-acp",
    ),
    AcpAgent(
        "kimi",
        "Kimi Code",
        "kimi",
        "npm install -g @moonshot-ai/kimi-code",
        "MIT",
        kimi,
        args=("acp",),
        ask_mode="default",
        checked="2.11.1",
        honours=("steps", "subagents", "engine_tools"),
        withheld="not yet run against a local engine",
    ),
    AcpAgent(
        "vibe",
        "Mistral Vibe",
        "vibe-acp",
        "uv tool install mistral-vibe",
        "Apache-2.0",
        vibe,
        ask_mode="ask",
        checked="3.2.8",
        honours=("engine_tools",),
        withheld="not yet run against a local engine",
    ),
    AcpAgent(
        "dsh",
        "DeepSeek Harness",
        "dsh",
        "npm install -g @deepseek-ai/dsh  (Node 24.22.3 or newer, or 26.13.1 or newer)",
        "MIT",
        dsh.setup,
        args=("--profile", dsh.PROFILE),
        select_model=True,
        checked="0.4.0-rc.2",
        withheld="a command that changes nothing, a network request included, runs without asking",
    ),
)
