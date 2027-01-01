"""Agents that speak the Agent Client Protocol (https://agentclientprotocol.com), through the official Python SDK
(``agent-client-protocol``, Apache-2.0). ``acp_agents.py`` is the table of them: one entry per agent.

The SDK does the protocol (framing, requests, schema). Starting the process, its process group, the approval step and the
normalized events stay here. A permission request waits for the console's answer. Only one-time answers are ever sent to
an agent: "always" is kept by the console, for edits, so no agent widens what it may do without asking. While planning,
every request is refused.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from acp import PROTOCOL_VERSION, RequestError, connect_to_agent
from acp.schema import (
    AllowedOutcome,
    AudioContentBlock,
    DeniedOutcome,
    EmbeddedResourceContentBlock,
    HttpMcpServer,
    ImageContentBlock,
    RequestPermissionResponse,
    ResourceContentBlock,
    TextContentBlock,
    TextResourceContents,
)

from .. import events, orphans
from ..harness import (
    LINE_LIMIT,
    Adapter,
    Detection,
    Emit,
    HarnessError,
    HarnessProcess,
    SessionSpec,
    clean_env,
    read_lines,
    search_path,
    stop_tree,
)
from . import media
from .diffs import unified_new_file, unified_replace

VERBS = {
    "read": "read",
    "edit": "edit",
    "execute": "bash",
    "search": "grep",
    "fetch": "webfetch",
    "delete": "edit",
    "move": "edit",
}
STATUS = {
    "pending": "running",
    "in_progress": "running",
    "completed": "done",
    "failed": "error",
}
_KNOWN = {"read", "write", "edit", "bash", "grep", "glob", "find", "ls", "webfetch"}


class _UnknownNotices(logging.Filter):
    """Agents send notifications of their own (``qwen/notify/...``); the SDK logs each with a traceback."""

    def filter(self, record: logging.LogRecord) -> bool:
        error = record.exc_info[1] if record.exc_info else None
        return not (isinstance(error, RequestError) and error.code == -32601)


logging.getLogger("acp.connection").addFilter(_UnknownNotices())


@dataclass(frozen=True)
class AcpAgent:
    """One table entry. ``setup`` writes the agent's private config under ``home`` and returns its environment."""

    name: str
    label: str
    binary: str
    install: str
    licence: str
    setup: Callable[[SessionSpec, Path], dict[str, str]]
    args: tuple[str, ...] = ()
    ask_mode: str | None = None  # the ACP mode in which writes and commands ask
    plan_mode: str | None = None  # only where the agent itself refuses changes
    select_model: bool = False  # the model is a session config option, not the config
    # ``_meta`` of session/new, built for the project
    session_meta: Callable[[SessionSpec], dict[str, Any]] | None = None
    checked: str = ""  # the version the safety results were proven with
    honours: tuple[
        str, ...
    ] = ()  # the settings its config takes (``Detection.honours``)
    # it gets the engine's server from its own config (``setup``), not from the ACP session
    own_mcp: bool = False
    # why the agent may not work in this project (it would run the project's code by itself); None when it may
    refuses: Callable[[SessionSpec], str | None] | None = None
    # another program that must also be installed, and whose version is the one shown and checked
    version_of: str = ""
    withheld: str = ""  # why it is not offered; empty when it is
    # where the agent and the program that speaks ACP are two installs: the agent's own program,
    # and the command that installs the ACP one alone
    base: str = ""
    adapter_install: str = ""
    # for an agent whose mode is switched by a slash command of its own extension, not by ACP's session modes:
    # the command's name, and what it answers
    mode_command: str = ""
    mode_said: str = ""
    # turns a permission request in the agent's own words into an ordinary tool call
    describe: Callable[[dict[str, Any]], dict[str, Any]] | None = None

    @property
    def modes(self) -> tuple[str, ...]:
        both = self.plan_mode or self.mode_command
        return ("build", "plan") if both else ("build",)


def agent_env(home: Path, extra: dict[str, str]) -> dict[str, str]:
    """``HOME`` is the console's own directory, so the person's agent configs, skills and hooks are never seen.
    Their git identity is not an agent's config, and commands the agent runs still need it."""
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    git = Path.home() / ".gitconfig"
    return clean_env(
        {
            **({"GIT_CONFIG_GLOBAL": str(git)} if git.is_file() else {}),
            **extra,
            "HOME": str(home),
        }
    )


def diff_of(content: Any) -> tuple[str | None, str | None]:
    """The unified diff of every ``diff`` content item of an ACP tool call, and the first one's file path. The person
    who is asked sees all that would change."""
    diffs: list[str] = []
    first: str | None = None
    for item in content or []:
        if isinstance(item, dict) and item.get("type") == "diff":
            path = str(item.get("path", ""))
            old, new = item.get("oldText"), str(item.get("newText", ""))
            diffs.append(
                unified_replace(path, str(old), new)
                if old
                else unified_new_file(path, new)
            )
            first = path if first is None else first
    return ("".join(diffs), first) if diffs else (None, None)


def files_of(call: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """Every file a call names, wherever it names it."""
    found: list[Any] = [
        item.get("path")
        for item in call.get("content") or []
        if isinstance(item, dict) and item.get("type") == "diff"
    ]
    found += [loc.get("path") for loc in call.get("locations") or []]
    found += [
        args.get(k)
        for k in ("path", "file_path", "filePath", "filepath", "notebook_path")
    ]
    changes = args.get("changes")
    if isinstance(changes, dict):
        found += list(changes)
    elif isinstance(changes, list):
        for change in changes:
            if isinstance(change, dict):
                found += [change.get("path"), change.get("move_path")]
    return [str(p) for p in found if p]


def text_of(content: Any) -> str:
    parts: list[str] = []
    for item in content or []:
        if isinstance(item, dict) and item.get("type") == "content":
            block = item.get("content") or {}
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
    return "".join(parts)


def args_of(call: dict[str, Any]) -> dict[str, Any]:
    """The tool's arguments: ``rawInput``, else the JSON some agents put in the call's text while it is pending."""
    raw = call.get("rawInput")
    if isinstance(raw, dict) and raw:
        return raw
    text = text_of(call.get("content")).strip()
    if text.startswith("{"):
        with contextlib.suppress(ValueError):
            found = json.loads(text)
            if isinstance(found, dict):
                return found
    return {}


def name_of(call: dict[str, Any]) -> str:
    """The tool's name in the console's vocabulary: ACP's ``kind`` when it has one, else the title's first word."""
    kind = str(call.get("kind") or "")
    if kind in VERBS:
        return VERBS[kind]
    title = str(call.get("title") or "").split(" ")[0].lower()
    title = "bash" if title == "shell" else title
    return title if title in _KNOWN else (kind or "tool")


def file_of(call: dict[str, Any], args: dict[str, Any]) -> str | None:
    if args.get("command"):  # a command's location is where it runs, not a file
        return None
    _diff, path = diff_of(call.get("content"))
    locations = call.get("locations") or []
    found = (
        path
        or (locations[0].get("path") if locations else None)
        or args.get("path")
        or args.get("file_path")
        or args.get(
            "filePath"
        )  # opencode, of the call; ``filepath`` of its request for permission
        or args.get("filepath")
    )
    return str(found) if found else None


def change_of(call: dict[str, Any], args: dict[str, Any]) -> str | None:
    """The call's diff: the agent's own, else one built from the arguments of a write or an edit."""
    diff, _path = diff_of(call.get("content"))
    path, name = file_of(call, args), name_of(call)
    given = args.get("diff")
    if not diff and isinstance(given, str) and "\n@@" in f"\n{given}":
        return given  # opencode asks with the finished diff among the arguments
    if diff or not path or name not in ("write", "edit"):
        return diff
    old = args.get("old_string", args.get("oldText", args.get("oldString")))
    new = args.get("new_string", args.get("newText", args.get("newString")))
    if isinstance(old, str) and isinstance(new, str):
        return unified_replace(path, old, new)
    content = args.get("content")
    return unified_new_file(path, content) if isinstance(content, str) else None


def approval_kind(call: dict[str, Any], args: dict[str, Any]) -> str:
    """``shell`` whenever there is a command to run: it is never answered "always", whatever the agent calls it."""
    name = name_of(call)
    if args.get("command") or name == "bash":
        return "shell"
    if (
        name in ("edit", "write")
        or str(call.get("kind")) in ("edit", "delete", "move")
        or diff_of(call.get("content"))[0]
    ):
        return "edit"
    return "other"


class AcpProcess(HarnessProcess):
    """One ACP agent for one session; also the SDK's ``Client`` (what the agent may ask of the console)."""

    def __init__(
        self, spec: SessionSpec, emit: Emit, argv: list[str], agent: AcpAgent
    ) -> None:
        super().__init__(spec, emit)
        self.argv = argv
        self.agent = agent
        self.proc: asyncio.subprocess.Process | None = None
        self.conn: Any = None
        self.session_id = ""
        self._tasks: set[asyncio.Task[Any]] = set()
        self._permissions: dict[
            str, tuple[asyncio.Future[str | None], list[tuple[str, str]], str]
        ] = {}  # approval id -> (answer, [(option kind, option id)], approval kind)
        self._tools: dict[str, dict[str, Any]] = {}
        self._closed = False
        self._stderr = ""
        self._msg = 0
        self._last_kind = ""
        self._mode: str | None = None  # the ACP mode the agent says it is in
        self._mode_option: str | None = None  # set when modes are a config option
        self._edits_allowed = False
        # a request counts only while the person's message is being worked on
        self._turn = False
        self._cancelled = False
        self._prompt: asyncio.Task[None] | None = None
        self._commands: set[str] = set()  # slash commands the agent advertises
        self._listed = asyncio.Event()
        self._hearing: list[str] | None = None  # text of a mode command's reply
        self._takes: Any = None  # the agent's prompt capabilities
        self._kept = media.Kept((spec.project, spec.private_home))

    # ── lifecycle ───────────────────────────────────────────────────────────
    def _check_project(self) -> None:
        why = self.agent.refuses(self.spec) if self.agent.refuses else None
        if why:
            raise HarnessError(
                f"{self.agent.label} would run this project's code without asking: {why}."
            )

    async def start(self) -> None:
        home = self.spec.private_home
        env = agent_env(home, self.agent.setup(self.spec, home))
        self._check_project()  # after ``setup``: a check may compare with what it wrote
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                *self.agent.args,
                cwd=str(self.spec.project),
                env=env,
                start_new_session=True,
                limit=LINE_LIMIT,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as e:
            raise HarnessError(f"{self.argv[0]} could not start: {e}") from e
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        # recorded now: a console killed while the agent starts must still find it at the next start
        await asyncio.to_thread(orphans.record, self.proc.pid)
        if self._closed:
            await stop_tree(self.proc)
            raise HarnessError("The session was closed while the agent was starting.")
        # only the calls this class takes: the SDK answers the others (files, terminals) itself
        self.conn = connect_to_agent(cast(Any, self), self.proc.stdin, self.proc.stdout)
        self._track(
            asyncio.create_task(
                read_lines(self.proc.stderr, self._on_stderr), name="acp-stderr"
            )
        )
        self._track(asyncio.create_task(self._watch_exit(), name="acp-exit"))
        hello = await self._ask(
            "initialize",
            self.conn.initialize(protocol_version=PROTOCOL_VERSION),
            90,
        )
        can = hello.agent_capabilities
        self._takes = can.prompt_capabilities if can else None
        servers = self._engine_tools(can) if self.spec.engine_tools else []
        made = await self._ask(
            "session/new",
            self.conn.new_session(
                cwd=str(self.spec.project),
                mcp_servers=servers,
                **(
                    self.agent.session_meta(self.spec)
                    if self.agent.session_meta
                    else {}
                ),
            ),
            60,
        )
        self.session_id = made.session_id
        options = [
            o.model_dump(mode="json", by_alias=True, exclude_none=True)
            for o in made.config_options or []
        ]
        self._mode = made.modes.current_mode_id if made.modes else None
        offered = [m.id for m in made.modes.available_modes] if made.modes else []
        choice = next((o for o in options if o.get("category") == "mode"), None)
        if not made.modes and choice:  # some agents offer modes as a config option
            self._mode_option = choice["id"]
            self._mode = choice.get("currentValue")
            offered = [c.get("value") for c in _flat(choice)]
        for mode in (self.agent.ask_mode, self.agent.plan_mode):
            if mode and mode not in offered:
                raise HarnessError(
                    f"This {self.agent.label} has no {mode!r} mode, so it cannot be held to asking first."
                )
        if self.agent.mode_command:
            # the command comes from our own extension: without it the agent asks nothing, so do not start
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._listed.wait(), 30)
            if self.agent.mode_command not in self._commands:
                raise HarnessError(
                    f"{self.agent.label} did not load the Yunshu gate. {self._stderr}"
                )
        await self._enter(self.spec.mode)
        if self.agent.select_model:
            await self._select_model(options)

    def _engine_tools(self, can: Any) -> list[Any]:
        """The engine's MCP server for this session. Every call of it must come to the console as a request."""
        label = self.agent.label
        # only an agent a run showed asking before every call of a server's tool is given the engine's
        if "engine_tools" not in self.agent.honours:
            raise HarnessError(f"{label} is not offered the engine's tools.")
        if self.spec.api_key:
            raise HarnessError(
                "The engine asks for a credential, and the console does not give its own to an agent's tool server. "
                "The engine's tools need a key of their own."
            )
        if self.agent.own_mcp:
            return []
        if not (can and can.mcp_capabilities and can.mcp_capabilities.http):
            raise HarnessError(f"{label} takes no MCP server over HTTP.")
        url = self.spec.engine_url.rstrip("/") + "/v1/mcp"
        return [HttpMcpServer(type="http", name="yunshu", url=url, headers=[])]

    def attach(
        self, attachments: list[dict[str, Any]]
    ) -> tuple[list[Any], list[dict[str, str]]]:
        """Each file inside the prompt where the agent says it takes that kind, else a link to it in the session's own
        folder, which every agent must accept."""
        if len(attachments) > media.MAX_ATTACHMENTS:
            raise HarnessError(f"At most {media.MAX_ATTACHMENTS} attachments at once.")
        blocks: list[Any] = []
        how: list[dict[str, str]] = []
        can = self._takes
        for raw in attachments:
            try:
                name, mime, data = media.attachment(raw)
            except ValueError as e:
                raise HarnessError(str(e)) from e
            text = None
            if mime.startswith("text/") or mime == "application/json":
                with contextlib.suppress(UnicodeDecodeError):
                    text = data.decode()
            way = "inline"
            encoded = base64.b64encode(data).decode()
            if mime in media.PICTURES and can and can.image:
                blocks.append(
                    ImageContentBlock(type="image", mime_type=mime, data=encoded)
                )
            elif mime in media.SOUNDS and can and can.audio:
                blocks.append(
                    AudioContentBlock(type="audio", mime_type=mime, data=encoded)
                )
            elif text is not None and can and can.embedded_context:
                blocks.append(
                    EmbeddedResourceContentBlock(
                        type="resource",
                        resource=TextResourceContents(
                            uri=f"file:///{name}", mime_type=mime, text=text
                        ),
                    )
                )
            else:
                way = "link"
                path = media.place(self.spec.private_home, name, data)
                blocks.append(
                    ResourceContentBlock(
                        type="resource_link",
                        name=name,
                        uri=path.as_uri(),
                        mime_type=mime,
                        size=len(data),
                    )
                )
            entry = {"name": name, "mime": mime, "sent": way}
            if (
                mime in media.PICTURES
            ):  # shown with the message, within the session's budget for pictures
                shown = self._kept.item(
                    {"type": "image", "mimeType": mime, "data": encoded}
                )
                if shown and shown.get("data"):
                    entry["data"] = shown["data"]
            how.append(entry)
        return blocks, how

    async def _ask(self, what: str, call: Any, timeout: float) -> Any:
        """One request to the agent, its failure worded for the person."""
        try:
            return await asyncio.wait_for(call, timeout)
        except RequestError as e:
            detail = (e.data or {}).get("details") if isinstance(e.data, dict) else None
            raise HarnessError(
                f"{what} failed: {self._hidden(str(detail or e))}\n{self._stderr}".strip()
            ) from e
        except TimeoutError as e:
            raise HarnessError(
                f"{what} got no answer within {timeout:.0f} s.\n{self._stderr}".strip()
            ) from e
        except ConnectionError as e:
            raise HarnessError(
                f"{self.agent.label} closed the connection during {what}.\n{self._stderr}".strip()
            ) from e

    async def _select_model(self, options: list[dict[str, Any]]) -> None:
        """Pick the session's model from the ACP config option ``model``: the one named like ours."""
        model = next(
            (
                o
                for o in options
                if o.get("id") == "model" or o.get("category") == "model"
            ),
            None,
        )
        mine = next(
            (c for c in _flat(model or {}) if c.get("name") == self.spec.model), None
        )
        if model is None or mine is None:
            raise HarnessError(
                f"The agent does not offer the model {self.spec.model!r}."
            )
        if mine.get("value") != model.get("currentValue"):
            await self._ask(
                "choosing the model",
                self.conn.set_config_option(
                    session_id=self.session_id,
                    config_id=model["id"],
                    value=mine["value"],
                ),
                30,
            )

    def _wanted(self, mode: str) -> str | None:
        return self.agent.plan_mode if mode == "plan" else self.agent.ask_mode

    async def _enter(self, mode: str) -> None:
        if self.agent.mode_command:
            await self._command_mode(mode)
            return
        wanted = self._wanted(mode)
        # some agents fail when asked for the mode they are already in
        if wanted and wanted != self._mode:
            await self._ask(
                "changing the mode",
                self.conn.set_config_option(
                    session_id=self.session_id,
                    config_id=self._mode_option,
                    value=wanted,
                )
                if self._mode_option
                else self.conn.set_session_mode(
                    session_id=self.session_id, mode_id=wanted
                ),
                30,
            )
            self._mode = wanted

    async def _command_mode(self, mode: str) -> None:
        """Run the extension's mode command, and believe the change only when it says so."""
        if mode == self._mode or (mode == "build" and self._mode is None):
            self._mode = mode  # a session starts in what its environment says
            return
        self._hearing = []
        try:
            await self._ask(
                "changing the mode",
                self.conn.prompt(
                    session_id=self.session_id,
                    prompt=[
                        TextContentBlock(
                            type="text",
                            text=f"/{self.agent.mode_command} {mode}",
                        )
                    ],
                ),
                30,
            )
            for _ in range(100):
                if f"{self.agent.mode_said} {mode}" in "".join(self._hearing):
                    break
                await asyncio.sleep(0.05)
            else:
                raise HarnessError(
                    f"{self.agent.label} did not confirm the mode change."
                )
        finally:
            self._hearing = None
        self._mode = mode

    def _hidden(self, text: str) -> str:
        """An error's text without the engine credential the agent was given."""
        key = self.spec.api_key
        return text.replace(key, "[key]") if len(key) >= 8 else text

    def _on_stderr(self, line: str) -> None:
        if line.strip():
            self._stderr = (self._stderr + "\n" + self._hidden(line.strip()))[-600:]

    async def _watch_exit(self) -> None:
        assert self.proc is not None
        code = await self.proc.wait()
        if not self._closed:
            self._turn = False
            self._settle()
            self.emit(
                events.error(
                    f"{self.argv[0]} exited unexpectedly (code {code}).\n{self._stderr}".strip()
                )
            )
            self.emit(events.status("error"))

    # ── commands ────────────────────────────────────────────────────────────
    async def set_mode(self, mode: str) -> None:
        if mode not in self.agent.modes:
            raise HarnessError("This agent has no plan mode.")
        await self._enter(mode)
        self.spec.mode = mode

    async def send(self, text: str, attachments: list[Any] | None = None) -> None:
        command = self.agent.mode_command
        if command and text.lstrip().startswith(f"/{command}"):
            raise HarnessError("Use the Build / Plan control to change the mode.")
        if self._prompt is not None and not self._prompt.done():
            raise HarnessError("The agent is still stopping the last message.")
        self._check_project()  # it may have appeared since the last turn
        self._cancelled = False
        # the agent may have changed its own mode since the last turn
        await self._enter(self.spec.mode)

        async def run() -> None:
            if self._cancelled:  # stopped before the agent was given the message
                self.emit(events.status("cancelled"))
                return
            self._turn = True
            try:
                res = await self.conn.prompt(
                    session_id=self.session_id,
                    prompt=[
                        TextContentBlock(type="text", text=text),
                        *(attachments or []),
                    ],
                )
            except ConnectionError:
                proc = self.proc
                assert proc is not None
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(proc.wait()), 2)
                if proc.returncode is None and not self._closed:
                    # still running but no longer heard: the exit watcher would never say so
                    self._settle()
                    self.emit(
                        events.error(
                            f"{self.agent.label} stopped answering.\n{self._stderr}".strip()
                        )
                    )
                    self.emit(events.status("error"))
                return
            except Exception as e:
                self._settle()
                data = getattr(e, "data", None)
                detail = data.get("details") if isinstance(data, dict) else None
                self.emit(
                    events.error(self._hidden(str(detail or e)) or "the agent failed")
                )
                self.emit(events.status("idle"))
                return
            finally:
                self._turn = False
            self._settle()
            self._turn_usage((res.field_meta or {}).get("quota"))
            self.emit(
                events.status("cancelled" if res.stop_reason == "cancelled" else "idle")
            )

        self._prompt = asyncio.create_task(run(), name="acp-prompt")
        self._track(self._prompt)

    def _track(self, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def answer(self, approval_id: str, decision: str) -> None:
        waiting = self._permissions.pop(approval_id, None)
        if waiting is None:
            raise HarnessError("That approval is no longer pending.")
        answer, options, kind = waiting
        if decision == "always" and kind == "edit":
            self._edits_allowed = True
        if not answer.done():
            answer.set_result(_option(options, decision != "reject"))
        self.emit(events.event(events.APPROVAL_DONE, id=approval_id, decision=decision))
        self.emit(events.status("running"))

    def _drop_permissions(self) -> None:
        for answer, _options, _kind in self._permissions.values():
            if not answer.done():
                answer.set_result(None)  # the outcome "cancelled"
        self._permissions.clear()

    def _settle(self) -> None:
        """The turn is over: a request still open is refused, and no device goes on offering it."""
        self._tools.clear()
        left = list(self._permissions)
        self._drop_permissions()
        for aid in left:
            self.emit(events.event(events.APPROVAL_DONE, id=aid, decision="reject"))

    async def cancel(self) -> None:
        self._cancelled = True
        if self.proc is not None and self.proc.returncode is None and self.session_id:
            with contextlib.suppress(ConnectionError):
                await self.conn.cancel(session_id=self.session_id)
            self._drop_permissions()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._drop_permissions()
        if self.proc is not None and self.proc.stdin is not None:
            with contextlib.suppress(Exception):
                self.proc.stdin.close()
        tasks = list(self._tasks)
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self.conn is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.conn.close(), 5)
        if self.proc is not None:
            await stop_tree(self.proc)

    # ── what the agent sends (the SDK calls these) ──────────────────────────
    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self._update(update.model_dump(mode="json", by_alias=True, exclude_none=True))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any
    ) -> RequestPermissionResponse:
        chosen = await self._permission(
            tool_call.model_dump(mode="json", by_alias=True, exclude_none=True),
            [(o.kind, o.option_id) for o in options],
        )
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=chosen)
            if chosen
            else DeniedOutcome(outcome="cancelled")
        )

    async def _permission(
        self, call: dict[str, Any], options: list[tuple[str, str]]
    ) -> str | None:
        """The id of the option to answer with, once the console has decided; None is "cancelled"."""
        if not self._turn or self._cancelled:
            return (
                None  # no message is being worked on: "cancelled", and nobody is asked
            )
        if self.agent.describe:
            call = self.agent.describe(call)
        cid = str(call.get("toolCallId", ""))
        known = {**self._tools.get(cid, {}), **{k: v for k, v in call.items() if v}}
        args = args_of(known)
        kind, path = approval_kind(known, args), file_of(known, args)
        if self.spec.mode == "plan":  # including a request to leave plan mode
            return _option(options, False)
        if (
            kind == "edit"
            and str(known.get("kind")) not in ("delete", "move")
            and (self.spec.auto_approve_edits or self._edits_allowed)
            and (named := files_of(known, args))
            and all(_plain_file(self.spec.project, p) for p in named)
        ):
            return _option(options, True)
        aid = uuid.uuid4().hex[:10]
        answer: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        self._permissions[aid] = (answer, options, kind)
        command = args.get("command")
        self.emit(
            events.event(
                events.APPROVAL,
                id=aid,
                tool=cid or None,
                kind=kind,
                title=str(known.get("title") or "Approval"),
                detail=str(command) if command else None,
                diff=change_of(known, args),
                file=path,
                media=[
                    m
                    for c in call.get("content") or []
                    if c.get("type") == "content"
                    and (c.get("content") or {}).get("type") != "text"
                    and (m := self._kept.item(c.get("content")))
                ][: media.MAX_ATTACHMENTS]
                or None,
                options=list(events.DECISIONS),
            )
        )
        self.emit(events.status("waiting_approval"))
        return await answer

    # ── events ──────────────────────────────────────────────────────────────
    def _update(self, u: dict[str, Any]) -> None:
        kind = u.get("sessionUpdate")
        block = u.get("content") or {}
        if kind == "available_commands_update":
            self._commands = {c["name"] for c in u.get("availableCommands") or []}
            self._listed.set()
        elif kind in ("agent_message_chunk", "agent_thought_chunk"):
            self._usage((u.get("_meta") or {}).get("usage"))
            if not (isinstance(block, dict) and block.get("type") == "text"):
                if item := self._kept.item(block):
                    self.emit(events.event(events.MEDIA, items=[item]))
                return
            if not block.get("text"):
                return
            if self._hearing is not None:  # the answer to a mode command, not a reply
                self._hearing.append(str(block["text"]))
                return
            if kind != self._last_kind:
                self._msg += 1
            self._last_kind = str(kind)
            make = events.text if kind == "agent_message_chunk" else events.reasoning
            self.emit(make(f"m{self._msg}", str(block["text"])))
        elif kind in ("tool_call", "tool_call_update"):
            self._last_kind = ""
            self._tool(u)
        elif kind == "current_mode_update":
            self._moved(u.get("currentModeId"))
        elif kind == "config_option_update" and self._mode_option:
            for option in u.get("configOptions") or []:
                value = option.get("currentValue")
                if option.get("id") == self._mode_option and value != self._mode:
                    self._moved(value)

    def _moved(self, mode: Any) -> None:
        """The agent changed mode by itself. Anything looser than what was asked for is put back."""
        self._mode = str(mode) if mode else None
        if self._mode in (None, self._wanted(self.spec.mode), self.agent.plan_mode):
            return

        async def back() -> None:
            try:
                await self._enter(self.spec.mode)
            except HarnessError as e:
                self.emit(events.error(str(e)))
                await self.cancel()

        self._track(asyncio.create_task(back(), name="acp-mode"))

    def _usage(self, usage: Any) -> None:
        if isinstance(usage, dict):
            given = usage.get("inputTokens", usage.get("input_tokens"))
            made = usage.get("outputTokens", usage.get("output_tokens"))
            if given or made:
                self.emit(
                    events.event(
                        events.USAGE,
                        input=given,
                        output=made,
                        reasoning=usage.get("thoughtTokens") or None,
                    )
                )

    def _turn_usage(self, quota: Any) -> None:
        if isinstance(quota, dict):
            self._usage(quota.get("token_count"))

    def _tool(self, u: dict[str, Any]) -> None:
        cid = str(u.get("toolCallId", ""))
        prev = self._tools.setdefault(cid, {})
        for k in ("title", "kind", "status", "rawInput", "content", "locations"):
            if u.get(k):
                prev[k] = u[k]
        args = args_of(prev)
        status = STATUS.get(str(prev.get("status", "pending")), "running")
        out = text_of(prev.get("content"))
        path = file_of(prev, args)
        # each update's content replaces the last. Some agents put an MCP tool's picture only in ``rawOutput``
        inside = [
            c.get("content")
            for c in u.get("content") or []
            if c.get("type") == "content"
        ]
        shown = [b for b in inside if (b or {}).get("type") != "text"] or [
            b for b in _mcp_result(u.get("rawOutput")) if b.get("type") != "text"
        ]
        if inside or shown:
            prev["media"] = [m for b in shown if (m := self._kept.item(b))][
                : media.MAX_ATTACHMENTS
            ]
        self.emit(
            events.event(
                events.TOOL,
                id=cid,
                name=name_of(prev),
                title=str(prev.get("title") or prev.get("kind") or "tool"),
                status=status,
                input=args or None,
                output=out[:4000] if out else None,
                diff=change_of(prev, args),
                file=path,
                media=prev.get("media") or None,
            )
        )


def _mcp_result(raw: Any) -> list[Any]:
    """The content blocks of an MCP ``CallToolResult`` inside a tool call's raw output (the same shape as ACP's)."""
    result = raw.get("result", raw) if isinstance(raw, dict) else None
    found = result.get("content") if isinstance(result, dict) else None
    return [b for b in found if isinstance(b, dict)] if isinstance(found, list) else []


def _flat(option: dict[str, Any]) -> list[dict[str, Any]]:
    """The choices of a select config option, its groups opened."""
    return [
        c
        for g in option.get("options") or []
        for c in (g.get("options") or [] if "options" in g else [g])
    ]


def _option(options: list[tuple[str, str]], allow: bool) -> str | None:
    """The one-time option of the decision; an "always" option is never picked to allow."""
    # Codex has two refusals: "decline" lets the turn go on, the other ends it
    options = sorted(options, key=lambda o: o[1] != "decline")
    kinds = ("allow_once",) if allow else ("reject_once", "reject_always")
    for kind in kinds:
        for have, option_id in options:
            if have == kind:
                return option_id
    return None


# files an agent reads as its own settings, which can make it run commands
_AGENT_SETTINGS = {"opencode.json", "opencode.jsonc"}


def _plain_file(project: Path, path: str | None) -> bool:
    """Whether an edit may go without asking: a file inside the project, and not under a dot name (hooks, git and
    agent settings live there and can run commands)."""
    # ``~`` and ``@`` are prefixes some agents expand before they open the file; a URI is not a path
    if not path or path.startswith(("~", "@", "file:")) or "\0" in path:
        return False
    joined = os.path.join(project, path)
    # ``..`` after a symlink means one place to the system and another to a program that tidies the text first
    for target in (joined, os.path.normpath(joined)):
        try:
            inside = Path(target).resolve().relative_to(project.resolve())
        except (ValueError, OSError):
            return False
        # the file system of a Mac does not tell names apart by case
        if inside.name.lower() in _AGENT_SETTINGS or any(
            part.startswith(".") for part in inside.parts
        ):
            return False
    return True


class AcpAdapter(Adapter):
    """The adapter of one table entry."""

    def __init__(self, agent: AcpAgent) -> None:
        self.agent = agent
        self.name, self.label = agent.name, agent.label
        self.binary, self.modes = agent.binary, agent.modes
        self.checked, self.honours = agent.checked, agent.honours

    def install_hint(self) -> str | None:
        return self.agent.install

    def executable(self) -> str | None:
        if self.agent.version_of and not shutil.which(
            self.agent.version_of, path=search_path()
        ):
            return None
        return super().executable()

    def detect(self) -> Detection:
        found = super().detect()
        a = self.agent
        if (
            found.installed
            or not a.base
            or shutil.which(a.binary, path=search_path())
            or not shutil.which(a.base, path=search_path())
        ):
            return found
        return replace(
            found,
            install=a.adapter_install,
            needs=a.binary,
            note=f"Needs its adapter {a.binary}.",
        )

    def version_path(self, path: str) -> str:
        if self.agent.version_of:
            return shutil.which(self.agent.version_of, path=search_path()) or path
        return path

    def version_env(self) -> dict[str, str]:
        # asking for the version must not read or write the person's config either
        home = SessionSpec(self.name, Path("/"), "", "").home / self.name / "home"
        return agent_env(home, {})

    def create(self, spec: SessionSpec, emit: Emit) -> HarnessProcess:
        path = self.executable()
        if not path:
            raise HarnessError(
                f"{self.label} is not installed ({self.agent.install.split('  ')[0]})"
            )
        return AcpProcess(spec, emit, [path], self.agent)
