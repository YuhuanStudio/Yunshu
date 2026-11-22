"""Twelve parallel-tool prompts (each needs 2+ calls) as chat bodies for served_chat_probe.py, and the call-rate summary.

toolpar_prompts.py bodies > bodies.json          # greedy, thinking off
toolpar_prompts.py rate REPLIES.jsonl            # one served reply per line -> calls per prompt, rate of >= 2 calls
"""

from __future__ import annotations

import json
import sys

CITY = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


def tool(name: str, desc: str, params: dict | None = None) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params or CITY},
    }


def one_arg(key: str) -> dict:
    return {
        "type": "object",
        "properties": {key: {"type": "string"}},
        "required": [key],
    }


WEATHER = tool("get_weather", "Get the current weather for a city.")
TIME = tool("get_time", "Get the current time in a city.")
STOCK = tool(
    "get_stock_price", "Get the latest price of a stock ticker.", one_arg("ticker")
)
FILE = tool("read_file", "Read a text file.", one_arg("path"))
CALC = tool(
    "add",
    "Add two numbers.",
    {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
)
SEARCH = tool("search_web", "Search the web.", one_arg("query"))

PROMPTS: list[tuple[str, list[dict]]] = [
    (
        "Get the weather in Paris and the time in Tokyo. Call both tools now.",
        [WEATHER, TIME],
    ),
    (
        "What is the weather in London and in Berlin? Look both up at once.",
        [WEATHER, TIME],
    ),
    (
        "I need the current time in Sydney and in Cairo. Call the tool for each city.",
        [WEATHER, TIME],
    ),
    ("Check the stock prices of AAPL and MSFT together.", [STOCK, SEARCH]),
    (
        "Read /etc/hosts and /etc/shells and tell me what is in them. Use the tool for both files.",
        [FILE, SEARCH],
    ),
    ("Add 17 and 25, and also add 100 and 250. Call the tool twice.", [CALC, SEARCH]),
    (
        "Search the web for 'mlx apple silicon' and for 'qwen3 release notes' at the same time.",
        [SEARCH, FILE],
    ),
    (
        "Weather in Rome, weather in Madrid, weather in Lisbon. All three, now.",
        [WEATHER, TIME],
    ),
    ("Tell me the time in New York and the weather in Chicago.", [WEATHER, TIME]),
    (
        "Fetch the price of GOOG and of NVDA, and read the file notes.txt.",
        [STOCK, FILE],
    ),
    (
        "Look up the weather in Seoul and search the web for 'seoul subway map'.",
        [WEATHER, SEARCH],
    ),
    (
        "Get the time in Mumbai, the time in Dubai and the weather in Moscow in one go.",
        [WEATHER, TIME],
    ),
]


CITIES = [
    "Oslo",
    "Lima",
    "Kyoto",
    "Nairobi",
    "Vienna",
    "Hanoi",
    "Quito",
    "Perth",
    "Dublin",
    "Cairo",
    "Prague",
    "Austin",
]
TICKERS = ["TSLA", "AMD", "META", "ORCL", "INTC", "IBM", "UBER", "SHOP"]
TEMPLATES = [
    lambda i: (
        f"Tell me the weather in {CITIES[i % 12]} and in {CITIES[(i + 5) % 12]}. Use the tool for each city.",
        [WEATHER, TIME],
    ),
    lambda i: (
        f"What time is it in {CITIES[i % 12]} and in {CITIES[(i + 7) % 12]}? Call the tool for both.",
        [WEATHER, TIME],
    ),
    lambda i: (
        f"Get me the price of {TICKERS[i % 8]} and of {TICKERS[(i + 3) % 8]}.",
        [STOCK, SEARCH],
    ),
    lambda i: (
        f"Weather in {CITIES[i % 12]}, time in {CITIES[(i + 2) % 12]}: do both lookups now.",
        [WEATHER, TIME],
    ),
    lambda i: (f"Read the files /tmp/a{i}.txt and /tmp/b{i}.txt.", [FILE, SEARCH]),
    lambda i: (
        f"Add {i + 3} and {i + 9}, then add {i * 2} and {i + 1}. Call the tool twice.",
        [CALC, SEARCH],
    ),
    lambda i: (
        f"Search the web for 'news {CITIES[i % 12]}' and for 'weather {CITIES[(i + 1) % 12]}' together.",
        [SEARCH, FILE],
    ),
]


def bodies(n: int = 12) -> list[dict]:
    prompts = list(PROMPTS)
    i = 0
    while len(prompts) < n:
        prompts.append(TEMPLATES[i % len(TEMPLATES)](i))
        i += 1
    return [
        {
            "messages": [{"role": "user", "content": text}],
            "tools": tools,
            "max_tokens": 300,
            "temperature": 0,
            "enable_thinking": False,
        }
        for text, tools in prompts[:n]
    ]


def calls_in(reply: dict) -> int:
    msg = (reply.get("choices") or [{}])[0].get("message") or {}
    return len(msg.get("tool_calls") or [])


def rate(lines: list[str]) -> dict:
    counts = [calls_in(json.loads(x)) for x in lines if x.strip()]
    return {
        "prompts": len(counts),
        "calls": counts,
        "parallel": sum(1 for c in counts if c >= 2),
    }


def main(argv: list[str]) -> int:
    if argv[:1] == ["bodies"]:
        print(json.dumps(bodies(int(argv[1]) if len(argv) > 1 else 12)))
        return 0
    if argv[:1] == ["rate"]:
        with open(argv[1]) as f:
            print(json.dumps(rate(f.read().splitlines())))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
