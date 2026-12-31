# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/guides/console-agent.mdx).

# Embedded coding agent

The console's **Agent** page runs a coding agent in a project folder, against Yunshu's own endpoint. The agent runs as a
subprocess of the console process and is driven through the [Agent Client Protocol](https://agentclientprotocol.com); the
console shows its work and asks you when the agent asks.

| Agent | Program the console starts | Plan mode |
| --- | --- | --- |
| [opencode](https://github.com/sst/opencode) | `opencode acp` | yes |
| [Codex](https://github.com/openai/codex) | `codex-acp` | yes |
| [pi](https://github.com/badlogic/pi-mono) | `pi-acp`, with a small approval extension | yes |
| Qwen Code | `qwen --acp` | yes |
| Gemini CLI | `gemini --acp` | yes |
| Claude Code | `claude-agent-acp` | no |

Only agents that have been tried are offered. Goose, Kimi Code and Mistral Vibe are not yet: each is to run once against a
local engine first. DeepSeek Harness is not offered: it runs commands without asking.

## Using it

1. Install an agent yourself. The page lists what it finds on `PATH` and, for the others, the install command; it installs
   and downloads nothing.
2. Pick an agent and a project (or create an empty one), optionally allow edits for the session, and start.
3. A file change or a command shows what it will do, with **Allow**, **Allow edits this session** (file edits only) and
   **Deny**. Commands always ask. An edit goes without asking only after you allowed edits, and only when every file of it
   is inside the project and none is a settings or dot file. **Cancel** stops the turn; **End** closes the session.
4. Open the page on another device: the running session replays and follows live.

## Who may say yes

The page that starts a session is given a secret for it, once, and keeps it in the browser. Answering a request, **Allow
edits this session** and leaving plan mode need that secret: an agent's own commands run on the same Mac and must not be
able to approve themselves. A second tab of the same browser has it; another browser on the Mac does not, and can watch or
stop the session, then start a new one. From another machine (with `YUNSHU_AGENT_FROM_LAN=1`) the admin credential is
enough. Scripts send the `approval_secret` of the create answer as `X-Yunshu-Approval-Secret`.

## Access

- The Mac that runs Yunshu only, unless `YUNSHU_AGENT_FROM_LAN=1`. From another machine, and whenever a key is presented,
  it must be the engine token or an API key with the admin scope.
- A session's project must be inside `YUNSHU_AGENT_ROOTS` (default `~/Projects`), after symlinks and `..` are resolved.

## What the limits are not

- The project folder is where an agent **starts**, not a wall around it. The agent is an ordinary program of your user: it
  can read other files without asking, and a command you allow can change anything you can. The console serves it no file
  or terminal access of its own. Where an agent has a sandbox of its own (Qwen Code and Claude Code take the sandbox
  setting; Codex plans in a read-only one), that is the only wall, and it is the agent's.
- What asks before it acts is the agent's own behaviour. Review what you allow.
- The agent is given an engine credential for inference only, in its environment or its private config. Where the console's
  own credential has admin rights, the console registers a secret for the session with the engine: held in the engine's
  memory, not an API key (nothing on the Keys page, no change to who needs a key), revoked when the session ends and
  lapsing within 10 minutes if the console is gone. The config is in the session's own folder under `~/.yunshu/agent/`,
  removed with the session. This limits what the agent is handed, not what it can read: credentials kept in files of your
  user are within its reach like any other file.
- The `~/.yunshu/agent/` folders of earlier development builds are kept (they may hold your sessions and settings); only
  the credential written there is removed. You may delete them by hand.
- A project's own agent settings, plugins, hooks and MCP servers are not loaded; where an agent cannot be told not to load
  them, the console refuses to start it in that project and says why. Instruction files (`AGENTS.md`, `CLAUDE.md`) are read.

## API

`/v1/yunshu/agent/` (answered by `yunshu console`, not by the engine): `GET harnesses`, `GET|POST projects`,
`GET|POST sessions`, `GET|DELETE sessions/{id}`, `GET sessions/{id}/events` (SSE, `?after=<seq>` or `Last-Event-ID`),
`POST sessions/{id}/messages`, `POST sessions/{id}/approvals/{approval}` (`{"decision": "once" | "always" | "reject"}`),
`POST sessions/{id}/cancel`. The events are listed in `python/yunshu_console/agent/events.py`.

## Known limits

- Token counts show only for agents that report them in their replies; others show none.
- A project's own MCP servers, custom commands and agent settings are not used.
- opencode runs without subagents, and only the project's root instruction file is handed to opencode and Codex.

At most 8 sessions run at once. Sessions live in the console process: a restart ends them.

## Evidence

The unit tests drive the protocol, the approvals and the process handling with a stand-in agent
(`tests/fixtures/agent/fake_acp_agent.py`); they do not run any of the agents above.
