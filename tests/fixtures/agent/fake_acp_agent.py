"""A stand-in ACP agent on stdio for the adapter tests. The prompt's text says what it does; what it was told is written
to the file in ``FAKE_ACP_LOG``, one JSON message per line."""

import json
import os
import sys
import time

MODES = os.environ.get("FAKE_ACP_MODES", "default,plan,auto").split(",")
# how modes are offered: ACP session modes, a config option, or a slash command of an extension
STYLE = os.environ.get("FAKE_ACP_STYLE", "modes")
# what the agent says it takes: a JSON object, as ``agentCapabilities``
CAPS = json.loads(os.environ.get("FAKE_ACP_CAPS", "{}"))
BIG = "x" * (3 * 1024 * 1024)
mode = MODES[-1]
asked: dict[str, int] = {}  # permission request id -> prompt id
waiting = None  # a prompt that waits for session/cancel
reached: dict[str, int] = {}  # client request id -> prompt id
refused: list[int] = []
deaf: list[int] = []  # prompts that never end


def send(obj):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\n")
    sys.stdout.flush()


def update(body):
    send({"method": "session/update", "params": {"sessionId": "s1", "update": body}})


def say(text):
    update(
        {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": text},
        }
    )


def done(rid, reason="end_turn"):
    send({"id": rid, "result": {"stopReason": reason}})


def ask(rid, call):
    """One permission request; its answer ends the turn."""
    update({"sessionUpdate": "tool_call", "status": "pending", **call})
    asked[f"p{rid}"] = rid
    options = [
        {"optionId": k, "name": k, "kind": k}
        for k in ("allow_always", "allow_once", "reject_once")
    ]
    send(
        {
            "id": f"p{rid}",
            "method": "session/request_permission",
            "params": {
                "sessionId": "s1",
                "toolCall": {"toolCallId": call["toolCallId"]},
                "options": options,
            },
        }
    )


def edit(path):
    return {
        "toolCallId": "e1",
        "title": "write",
        "kind": "edit",
        "content": [{"type": "diff", "path": path, "newText": "new\n"}],
    }


def prompt(rid, text):
    global waiting
    word, _, rest = text.partition(" ")
    if word == "media":  # one of each kind, from the folder the prompt names
        for block in [
            {"type": "image", "mimeType": "image/png", "data": "aGVsbG8="},
            {"type": "audio", "mimeType": "audio/wav", "data": "aGVsbG8="},
            {"type": "image", "mimeType": "image/svg+xml", "data": "aGVsbG8="},
            {"type": "resource_link", "name": "web", "uri": "http://127.0.0.1:9/x.png"},
            {"type": "resource_link", "name": "in", "uri": f"file://{rest}/in.png"},
            {"type": "resource_link", "name": "out", "uri": "file:///etc/hosts"},
            {
                "type": "image",
                "mimeType": "image/png",
                "data": "x" * (12 * 1024 * 1024),
            },
        ]:
            update({"sessionUpdate": "agent_message_chunk", "content": block})
        update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "m1",
                "title": "draw",
                "status": "completed",
                "content": [
                    {
                        "type": "content",
                        "content": {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": "aGVsbG8=",
                        },
                    }
                ],
            }
        )
        done(rid)
    elif word == "/yunshu-mode":
        say(f"YS_MODE {rest}")
        done(rid)
    elif word == "gate":  # a gate's question: the tool call is in the title
        payload = {
            "kind": rest,
            "toolCallId": "g1",
            "file": None if rest == "shell" else "a.txt",
            "command": "ls" if rest == "shell" else None,
            "input": {"command": "ls"} if rest == "shell" else {"content": "new\n"},
        }
        asked[f"p{rid}"] = rid
        send(
            {
                "id": f"p{rid}",
                "method": "session/request_permission",
                "params": {
                    "sessionId": "s1",
                    "toolCall": {
                        "toolCallId": "ui-1",
                        "title": "YS_APPROVAL " + json.dumps(payload),
                        "kind": "other",
                    },
                    "options": [
                        {"optionId": k, "name": k, "kind": "allow_once"}
                        for k in ("once", "always")
                    ]
                    + [{"optionId": "reject", "name": "reject", "kind": "reject_once"}],
                },
            }
        )
    elif word == "two-refusals":
        asked[f"p{rid}"] = rid
        send(
            {
                "id": f"p{rid}",
                "method": "session/request_permission",
                "params": {
                    "sessionId": "s1",
                    "toolCall": {"toolCallId": "r1", "title": "bash"},
                    "options": [
                        {"optionId": "cancel", "name": "stop", "kind": "reject_once"},
                        {"optionId": "decline", "name": "go on", "kind": "reject_once"},
                    ],
                },
            }
        )
    elif word == "big":
        say(BIG)
        ask(
            rid,
            {
                "toolCallId": "b1",
                "title": "write",
                "kind": "edit",
                "content": [{"type": "diff", "path": "big.txt", "newText": BIG}],
            },
        )
    elif word == "shell":  # kind "other" with a command, as some agents send it
        ask(
            rid,
            {
                "toolCallId": "t1",
                "title": "shell · ls",
                "kind": "other",
                "rawInput": {"command": "ls"},
            },
        )
    elif word == "edit":
        ask(rid, edit(rest))
    elif word == "patch":  # one edit of several files, named by the prompt
        ask(
            rid,
            {
                "toolCallId": "p1",
                "title": "patch",
                "kind": "edit",
                "content": [
                    {"type": "diff", "path": p, "newText": f"{p}\n"}
                    for p in rest.split()
                ],
            },
        )
    elif word == "reach":  # asks the client for files and a terminal of its own
        for n, (name, params) in enumerate(
            [
                ("fs/read_text_file", {"path": "/etc/hosts"}),
                ("fs/write_text_file", {"path": "/tmp/x", "content": "x"}),
                ("terminal/create", {"command": "ls"}),
            ]
        ):
            reached[f"r{n}"] = rid
            send(
                {
                    "id": f"r{n}",
                    "method": name,
                    "params": {"sessionId": "s1", **params},
                }
            )
    elif word in ("leave", "leave-and-die"):  # asks, and ends without waiting
        update({"sessionUpdate": "tool_call", "status": "pending", **edit("a.txt")})
        send(
            {
                "id": f"l{rid}",
                "method": "session/request_permission",
                "params": {
                    "sessionId": "s1",
                    "toolCall": {"toolCallId": "e1"},
                    "options": [{"optionId": "y", "name": "y", "kind": "allow_once"}],
                },
            }
        )
        if word == "leave":
            done(rid)
        else:
            sys.exit(3)
    elif word == "late":  # asks after its turn has ended
        done(rid)
        send(
            {
                "id": "late",
                "method": "session/request_permission",
                "params": {
                    "sessionId": "s1",
                    "toolCall": {"toolCallId": "z1", "title": "bash"},
                    "options": [{"optionId": "y", "name": "y", "kind": "allow_once"}],
                },
            }
        )
    elif word == "deaf":  # takes no notice of being stopped
        ask(
            rid,
            {
                "toolCallId": "d1",
                "title": "bash",
                "kind": "execute",
                "rawInput": {"command": "sleep 9"},
            },
        )
        deaf.append(rid)
    elif word == "hang-up":  # stops talking and stays alive
        os.close(1)
        time.sleep(60)
    elif word == "complain":  # an error that quotes the credential it was given
        send(
            {
                "id": rid,
                "error": {"code": -32000, "message": f"bad key {rest}"},
            }
        )
    elif word == "switch":
        update({"sessionUpdate": "current_mode_update", "currentModeId": rest})
        say("switched")
        done(rid)
    elif word == "wait":
        ask(
            rid,
            {
                "toolCallId": "w1",
                "title": "bash",
                "kind": "execute",
                "rawInput": {"command": "sleep 9"},
            },
        )
        waiting = rid
    elif word == "exit":
        sys.stderr.write("boom\n")
        sys.stderr.flush()
        sys.exit(3)
    else:
        send({"method": "vendor/notify/hello", "params": {}})
        say("done")
        done(rid)


for line in sys.stdin:
    msg = json.loads(line)
    with open(os.environ["FAKE_ACP_LOG"], "a") as log:
        log.write(json.dumps({**msg, "HOME": os.environ["HOME"]}) + "\n")
    method, rid = msg.get("method"), msg.get("id")
    if method == "initialize":
        send({"id": rid, "result": {"protocolVersion": 1, "agentCapabilities": CAPS}})
    elif method == "session/new":
        offered = {
            "modes": {
                "modes": {
                    "currentModeId": mode,
                    "availableModes": [{"id": m, "name": m} for m in MODES],
                }
            },
            "option": {
                "configOptions": [
                    {
                        "id": "mode",
                        "name": "Mode",
                        "category": "mode",
                        "type": "select",
                        "currentValue": mode,
                        "options": [{"value": m, "name": m} for m in MODES],
                    }
                ]
            },
        }.get(STYLE, {})
        send({"id": rid, "result": {"sessionId": "s1", **offered}})
        if STYLE == "command":
            update(
                {
                    "sessionUpdate": "available_commands_update",
                    "availableCommands": [{"name": "yunshu-mode", "description": "m"}],
                }
            )
    elif method == "session/set_config_option":
        mode = msg["params"]["value"]
        send({"id": rid, "result": {"configOptions": []}})
    elif method == "session/set_mode":
        mode = msg["params"]["modeId"]
        send({"id": rid, "result": {}})
    elif method == "session/prompt":
        prompt(rid, msg["params"]["prompt"][0]["text"])
    elif method == "session/cancel":
        if waiting is not None:
            done(waiting, "cancelled")
            waiting = None
    elif method is None and rid in reached:
        turn = reached.pop(rid)
        refused.append(msg.get("error", {}).get("code", msg.get("result")))
        if not reached:
            say(" ".join(map(str, refused)))
            done(turn)
    elif method is None and rid in asked:
        turn = asked.pop(rid)
        if turn != waiting and turn not in deaf:
            outcome = msg["result"]["outcome"]
            say(outcome.get("optionId") or outcome["outcome"])
            done(turn)
