# Embedded coding agent

The console's **Agent** page (`#/agent`, chord `g`) runs an open coding-agent harness in a project folder, against Yunshu's own
endpoint. The harness runs as a subprocess of the console process; the console shows its work in YunUI's agent chat and asks you
before it changes anything.

| Harness | Licence | Machine mode the console drives | Asks before |
| --- | --- | --- | --- |
| [opencode](https://github.com/sst/opencode) | MIT | `opencode serve` (HTTP + SSE, loopback, random password) | every file edit and shell command |
| [pi](https://github.com/badlogic/pi-mono) (`@earendil-works/pi-coding-agent`) | MIT | `pi --mode rpc` (JSONL) with a small approval extension | every file write, edit and shell command |
| [Codex](https://github.com/openai/codex) | Apache-2.0 | `codex app-server` (JSON-RPC), approval policy `untrusted`, `workspace-write` sandbox | every command and file change |
| [DeepSeek Harness](https://www.npmjs.com/package/@deepseek-ai/dsh) (`dsh`) | MIT | `dsh --profile acp` (Agent Client Protocol), `workspace-write` | what leaves its sandbox (workspace writes run inside it) |

Claude Code is not embedded: Anthropic's terms do not cover running it against another model, so it stays a client you run yourself against `/v1/messages` ([CLIENTS.md](CLIENTS.md)).

## Using it

1. Install a harness yourself. The page lists what it finds on `PATH` and, for the others, the install command; it never installs
   anything.
2. Pick a harness and a project, optionally "Auto-allow edits this session", and press Start. Say what to do.
3. Each write and command shows what it will do (a diff for edits) with **Allow**, **Allow edits this session** (file edits only)
   and **Deny**. Shell commands always ask. **Cancel** stops the turn; **End** closes the session.
4. Open `#/agent` on another device: the running session replays and follows live, and any device can answer an approval.

## Access and limits

- Any authenticated console user with the **admin** scope can use it: the engine token, or an API key with the admin scope, from
  loopback, the LAN or through the API. The person at the Mac (loopback peer and Host) is allowed as in the rest of the console.
  Everyone else, and a key without the admin scope, gets 403.
- The agent works only inside `YUNSHU_AGENT_ROOTS` (comma-separated directories, default `~/Projects`, editable in Settings).
  Symlinks and `..` are resolved before the check. Listing a directory lets every admin-scope user work under it.
- The harness gets the console's engine credential and a clean environment; at most 8 sessions run at once.
- dsh and Codex confine edits with their own sandbox; opencode and pi ask per action. Neither is a security boundary against a
  hostile model: review what you allow.

## API

`/v1/yunshu/agent/` (answered by the console process, `yunshu console`, not by the engine's own app): `GET harnesses`, `GET projects`, `GET|POST sessions`, `GET sessions/{id}`, `GET sessions/{id}/events`
(SSE, `?after=<seq>` or `Last-Event-ID`), `POST sessions/{id}/messages`, `POST sessions/{id}/approvals/{approval}`
(`{"decision": "once" | "always" | "reject"}`), `POST sessions/{id}/cancel`, `DELETE sessions/{id}`. Events are normalized across
harnesses: `text`, `reasoning`, `tool` (with `diff`), `approval`, `approval_done`, `status`, `usage`, `error`
(`python/yunshu_console/agent/events.py`).

## Evidence

`scripts/dev/agent_e2e.py` drives a session through this API against an engine you started yourself (never production). Unit tests
replay recorded sessions of each harness (`tests/fixtures/agent/`); a whole opencode session runs against a scripted fake engine
without a GPU (`tests/unit/test_agent_routes.py`).
