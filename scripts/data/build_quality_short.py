"""Build scripts/data/quality_short.jsonl: the short conversations of ``yunshu-verify quality`` (paths ``short_*``).

96 conversations of three turns in ChatML, half with tool definitions and a tool call, half without. The first prompt runs from about 100 to about
4,000 tokens, so a request that comes back restores from 64 tokens to a few thousand and computes a short tail: the everyday case (a system
prompt or a tool list, then one more message), which the plain-text windows of quality_corpus.jsonl do not contain. ``turns`` are the character offsets at
which a server would be asked for a reply. Deterministic, no tokenizer: the texts come from quality_corpus.jsonl and the short questions below.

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
PER_KIND = 48
ASSISTANT = "<|im_start|>assistant\n<think>\n"
# half of the conversations think before they answer. Without a thought the served 4-bit Qwen4 is unstable at the first answer token (B-540)
CLOSED = "\n</think>\n\n"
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


FACTS = (
    ("What is the capital of Australia?", "The capital of Australia is Canberra."),
    ("How many bones does an adult human have?", "An adult human has 206 bones."),
    ("水的沸點在海拔三千公尺大約是幾度？", "大約是攝氏 90 度，因為氣壓比較低。"),
    ("Name three programming languages with garbage collection.", "Java, Go and Python all use garbage collection."),
    ("What does HTTP status 404 mean?", "It means that the server could not find the requested resource."),
    ("Translate 'good morning' into French.", "\"Good morning\" is \"bonjour\" in French."),
    ("Which planet has the most moons?", "Saturn has the most confirmed moons, more than 270."),
    ("請用一句話解釋什麼是遞迴。", "遞迴就是一個函式在執行過程中呼叫自己，直到遇到終止條件。"),
    ("Is 91 a prime number?", "No. 91 is 7 times 13."),
    ("Who wrote 'Pride and Prejudice'?", "Jane Austen wrote it; it was published in 1813."),
    ("What is the chemical symbol for tungsten?", "The symbol for tungsten is W, from its German name Wolfram."),
    ("Give me a synonym for 'quick'.", "\"Fast\" is a common synonym; \"rapid\" also works."),
    ("How long does light take from the Sun to the Earth?", "About eight minutes and twenty seconds."),
    ("Write a Python expression that reverses a string s.", "`s[::-1]` returns the reversed string."),
    ("日本的首都在哪裡？", "日本的首都是東京。"),
    ("What is the difference between a list and a tuple in Python?", "A list can be changed after it is created, a tuple cannot."),
    ("Convert 100 degrees Fahrenheit to Celsius.", "100 °F is about 37.8 °C."),
    ("Which ocean is the largest?", "The Pacific Ocean is the largest."),
    ("What does the git command 'rebase' do?", "It moves your commits onto another base commit and rewrites their history."),
    ("Who painted the ceiling of the Sistine Chapel?", "Michelangelo painted it between 1508 and 1512."),
    ("一公里等於幾英里？", "一公里大約等於 0.62 英里。"),
    ("Summarise the rule for 'its' and 'it's'.", "\"Its\" shows possession; \"it's\" is short for \"it is\" or \"it has\"."),
    ("What is the square root of 1,764?", "The square root of 1,764 is 42."),
    ("Which vitamin does sunlight help the body make?", "Sunlight helps the skin make vitamin D."),
    ("How do I undo the last commit but keep the changes?", "Run `git reset --soft HEAD~1`."),
    ("What language is spoken in Brazil?", "Portuguese is the official language of Brazil."),
    ("彩虹有哪幾種顏色？", "一般說是紅、橙、黃、綠、藍、靛、紫七種顏色。"),
    ("What is the boiling point of nitrogen?", "Nitrogen boils at about -196 °C at normal pressure."),
    ("Which is heavier, a litre of water or a litre of oil?", "A litre of water is heavier; oil floats on it."),
    ("What year did the Berlin Wall fall?", "The Berlin Wall fell in 1989."),
    ("Explain what a hash table is in one sentence.", "It stores values under keys and finds them by computing an index from the key."),
    ("How many strings does a violin have?", "A violin has four strings: G, D, A and E."),
    ("Can penguins fly?", "No, but they are excellent swimmers."),
    ("臺灣最高的山是哪一座？", "臺灣最高的山是玉山，海拔 3,952 公尺。"),
    ("What is 15 % of 240?", "15 % of 240 is 36."),
    ("What does DNS stand for?", "DNS stands for Domain Name System."),
    ("Which country gave the Statue of Liberty to the United States?", "France gave it as a gift in 1886."),
    ("What is the plural of 'phenomenon'?", "The plural is \"phenomena\"."),
    ("How often are leap years?", "Every four years, except for century years that cannot be divided by 400."),
    ("茶葉應該用多熱的水沖泡？", "綠茶用攝氏 75 到 80 度，紅茶用 95 度左右。"),
    ("What is the default port of HTTPS?", "HTTPS uses port 443 by default."),
    ("Which gas do plants take in for photosynthesis?", "Plants take in carbon dioxide."),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong, on 20 July 1969."),
    ("What is the SQL keyword to remove duplicates?", "Use `DISTINCT`, as in `SELECT DISTINCT name FROM users`."),
    ("How tall is Mount Everest?", "Mount Everest is 8,849 metres high."),
    ("What is an anagram of 'listen'?", "\"Silent\" is an anagram of \"listen\"."),
    ("為什麼天空是藍色的？", "因為大氣分子對波長較短的藍光散射得比較強。"),
    ("What is the smallest unit of life?", "The cell is the smallest unit of life."),
    ("Which two colours make green?", "Blue and yellow make green."),
    ("What does 'RSVP' mean on an invitation?", "It asks you to reply and say whether you will come."),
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


def thought(ask: str) -> str:
    """What a short reasoning about ``ask`` may look like; it stays in the history, as an agent client sends it back."""
    return f"The user asks: {' '.join(ask.split())[:160]} I know enough to answer this directly, so I keep the reply short."


def conversation(kind: str, i: int, rows: list[dict], qa: list) -> dict:
    rng = random.Random(f"{SEED}-{kind}-{i}")
    size = SIZES[i % len(SIZES)]
    text, turns = "", []

    def say(role: str, content: str) -> None:
        nonlocal text
        text += f"<|im_start|>{role}\n{content}{END}"

    def reply(content: str, ask: str) -> None:
        nonlocal text
        if i % 4 < 2:
            text += ASSISTANT + CLOSED
            turns.append(len(text))
        else:
            text += ASSISTANT
            turns.append(len(text))
            text += thought(ask) + CLOSED
        text += content + END

    plain = [w for w in rows if w["group"] in ("prose", "code", "zh")]
    source = plain[(i * 5 + (kind == "chat")) % len(plain)]["text"]
    if kind == "tools":
        ask, name, args, result, answer = ASKS[i % len(ASKS)]
        say("system", tools_system(rng, size, source))
        say("user", ask)
        call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        reply(f"<tool_call>\n{call}\n</tool_call>", ask)
        say("user", f"<tool_response>\n{result}\n</tool_response>")
        reply(answer, f"{ask} The tool has answered.")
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
        reply(a, q)
        q, a = qa[(2 * i + 1) % len(qa)]
        say("user", q)
        reply(a, q)
    q, a = qa[(2 * i + 60) % len(qa)]
    say("user", q)
    reply(a, q)
    return {
        "id": f"{kind}-{i:02d}",
        "group": kind,
        "thinking": i % 4 >= 2,
        "turns": turns,
        "text": text,
    }


def main() -> None:
    rows = [json.loads(x) for x in SOURCE.read_text().splitlines() if x.strip()]
    solved = problems(rows)
    # alternate sources, so the questions of one conversation differ in kind
    qa = [x for pair in zip(solved, FACTS, strict=False) for x in pair] + [
        *solved[len(FACTS) :]
    ]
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
