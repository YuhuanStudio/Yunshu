"""Build scripts/data/quality_short.jsonl: the short conversations of ``yunshu-verify quality`` (paths ``short_*``).

48 conversations of three turns in ChatML, half with tool definitions and a tool call, half without. The first prompt runs from about 100 to about
4,000 tokens, so a request that comes back restores from 64 tokens to a few thousand and computes a short tail: the everyday case (a system
prompt or a tool list, then one more message), which the plain-text windows of quality_corpus.jsonl do not contain. ``turns`` are the character offsets at
which a server would be asked for a reply. Deterministic, no tokenizer: the texts come from quality_corpus.jsonl.

    python scripts/data/build_quality_short.py
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SOURCE = Path(__file__).with_name("quality_corpus.jsonl")
OUT = Path(__file__).with_name("quality_short.jsonl")
SEED = 20261223
# characters of the first prompt; about 3.5 characters a token in these texts
SIZES = (350, 520, 735, 1050, 1500, 2100, 3000, 4200, 6000, 8400, 11500, 14000)
PER_KIND = 24
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
END = "<|im_end|>\n"

TOOLS = (
    ("get_weather", "Current weather and a three-day forecast for a city", {"city": "City name, e.g. Taipei", "unit": "celsius or fahrenheit"}),
    ("search_web", "Search the web and return the best results with their snippets", {"query": "What to search for", "limit": "Largest number of results"}),
    ("read_file", "Read a text file of the workspace, or a range of its lines", {"path": "Path relative to the workspace", "offset": "First line", "limit": "Number of lines"}),
    ("run_command", "Run a shell command in the workspace and return its output", {"command": "The command line", "timeout": "Seconds before it is stopped"}),
    ("create_event", "Add an event to the user's calendar", {"title": "Title of the event", "start": "Start time, ISO 8601", "minutes": "Length in minutes"}),
    ("send_email", "Send an e-mail from the user's account", {"to": "Recipient address", "subject": "Subject line", "body": "Plain-text body"}),
    ("convert_currency", "Convert an amount between two currencies at today's rate", {"amount": "The amount", "source": "ISO code", "target": "ISO code"}),
    ("list_issues", "List the open issues of a repository", {"repository": "owner/name", "label": "Only issues with this label"}),
)  # fmt: skip
ASKS = (
    ("What is the weather like in Kaohsiung tomorrow?", "get_weather", {"city": "Kaohsiung", "unit": "celsius"}, '{"tomorrow": "sunny", "high": 29, "low": 22}', "Tomorrow will be sunny in Kaohsiung, with a high of 29 °C and a low of 22 °C."),
    ("台北現在天氣如何？", "get_weather", {"city": "台北", "unit": "celsius"}, '{"now": "多雲", "temperature": 21, "humidity": 78}', "台北現在多雲，氣溫 21 度，濕度 78%。"),
    ("Show me the first 20 lines of the README.", "read_file", {"path": "README.md", "offset": 1, "limit": 20}, '{"lines": 20, "text": "# Notes\\nA small tool."}', "The file starts with the title \"Notes\" and one line: \"A small tool.\""),
    ("How many tests are there in this project?", "run_command", {"command": "ls tests | wc -l", "timeout": 10}, '{"exit": 0, "stdout": "148\\n"}', "There are 148 files in the tests folder."),
    ("Convert 250 euros to Japanese yen.", "convert_currency", {"amount": 250, "source": "EUR", "target": "JPY"}, '{"result": 40875.0}', "250 euros are about 40,875 yen at today's rate."),
    ("幫我把明天下午三點的會議加到行事曆，一小時。", "create_event", {"title": "會議", "start": "2026-12-24T15:00", "minutes": 60}, '{"ok": true, "id": "ev_19"}', "已經加好了：明天下午三點，會議，一小時。"),
    ("Which open bugs does the parser have?", "list_issues", {"repository": "acme/parser", "label": "bug"}, '{"issues": [{"id": 12, "title": "Crash on empty input"}]}', "One open bug: #12, \"Crash on empty input\"."),
    ("Find the release date of the new telescope.", "search_web", {"query": "new space telescope launch date", "limit": 3}, '{"results": [{"title": "Launch moved to May", "date": "2027-05-04"}]}', "The launch is planned for 4 May 2027."),
)  # fmt: skip


def tool_json(name: str, about: str, args: dict[str, str]) -> str:
    props = {k: {"type": "string", "description": v} for k, v in args.items()}
    return json.dumps(
        {"type": "function", "function": {"name": name, "description": about,
         "parameters": {"type": "object", "properties": props, "required": list(props)[:1]}}},
        ensure_ascii=False,
    )  # fmt: skip


def tools_system(rng: random.Random, size: int, filler: str) -> str:
    chosen = rng.sample(TOOLS, len(TOOLS))
    head = "You are a helpful assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n<tools>"
    tail = (
        "\n</tools>\n\nFor each function call, return a JSON object with the name and the arguments within <tool_call></tool_call> tags:\n<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    body, i = "", 0
    while True:
        name, about, args = chosen[i % len(chosen)]
        if (
            i >= len(chosen)
        ):  # more tools than the list has: named variants with a longer description, as MCP servers produce
            cut = (i * 131) % max(1, len(filler) - 400)
            about = f"{about}. {' '.join(filler[cut : cut + 300].split())}"
            name = f"{name}_{i // len(chosen)}"
        line = "\n" + tool_json(name, about, args)
        if body and len(head) + len(body) + len(line) + len(tail) > size:
            return head + body + tail
        body += line
        i += 1


def problems(rows: list[dict]) -> list[tuple[str, str]]:
    out = []
    for w in rows:
        if w["group"] == "math":
            for part in w["text"].split("Question: ")[1:-1]:
                q, sep, a = part.partition("\nSolution: ")
                if sep and a.strip():
                    out.append((q.strip(), a.strip()))
    return out


def conversation(kind: str, i: int, rows: list[dict], qa: list) -> dict:
    rng = random.Random(f"{SEED}-{kind}-{i}")
    size = SIZES[i % len(SIZES)]
    text, turns = "", []

    def say(role: str, content: str) -> None:
        nonlocal text
        text += f"<|im_start|>{role}\n{content}{END}"

    def reply(content: str) -> None:
        nonlocal text
        text += ASSISTANT
        turns.append(len(text))
        text += content + END

    plain = [w for w in rows if w["group"] in ("prose", "code", "zh")]
    source = plain[(i * 5 + (kind == "chat")) % len(plain)]["text"]
    if kind == "tools":
        ask, name, args, result, answer = ASKS[i % len(ASKS)]
        say("system", tools_system(rng, size, source))
        say("user", ask)
        call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        reply(f"<tool_call>\n{call}\n</tool_call>")
        say("user", f"<tool_response>\n{result}\n</tool_response>")
        reply(answer)
    else:
        q, a = qa[(2 * i) % len(qa)]
        doc = source[: max(0, size - len(q) - 160)]
        say(
            "system",
            "You are a careful assistant. Answer in the user's language and keep it short.",
        )
        say(
            "user",
            (f"Here is a text for later:\n\n{doc}\n\n" if len(doc) > 80 else "") + q,
        )
        reply(a)
        q, a = qa[(2 * i + 1) % len(qa)]
        say("user", q)
        reply(a)
    q, a = qa[(2 * i + 60) % len(qa)]
    say("user", q)
    reply(a)
    return {"id": f"{kind}-{i:02d}", "group": kind, "turns": turns, "text": text}


def main() -> None:
    rows = [json.loads(x) for x in SOURCE.read_text().splitlines() if x.strip()]
    qa = problems(rows)
    out = [
        conversation(k, i, rows, qa) for i in range(PER_KIND) for k in ("tools", "chat")
    ]
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    OUT.write_text(raw)
    print(
        len(out),
        "conversations,",
        len(raw) // 1024,
        "KiB,",
        hashlib.sha256(raw.encode()).hexdigest()[:16],
    )


if __name__ == "__main__":
    main()
