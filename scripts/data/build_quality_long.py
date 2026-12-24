"""Build scripts/data/quality_long.jsonl: twelve more long texts for ``yunshu-verify quality`` (scripts/kldcap/qlong.py).

Why: the main corpus has two long windows, and on 2026-12-24 a correct kernel lay 4.4 % further from the exact result on those two. Whether that belongs to the kernel or to the
two texts can only be seen on others.

How they were chosen, before any number was computed on them: what the server is used for, 16,000 tokens each. Four of code (long files in Python, C++, Go and TypeScript), three
agent transcripts with tool results, two of Chinese and two of English prose, one document that is mostly tables. All public or written by us; no conversation of a user. The
place in each source comes from a seeded draw, not from reading. No line of 60 characters or more also stands in the main corpus (checked here).

    python scripts/data/build_quality_long.py TOKENIZER_JSON REFERENCE_REPOS

``REFERENCE_REPOS`` holds the checkouts of llama.cpp (MIT), ollama (MIT), vllm (Apache-2.0) and sglang (Apache-2.0); their commits are written into each row. ``tarfile.py`` is
CPython's (PSF licence), of the running interpreter."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("quality_long.jsonl")
MAIN = Path(__file__).with_name("quality_corpus.jsonl")
TOKENS = 16_000
SEED = 20261224
ASKS = (
    "Where is a request's {word} checked, and what does the client see when it is refused?",
    "Find every place that reads {word} and tell me which of them can block.",
    "I get a 500 when {word} is missing. Find the cause and say how you would fix it.",
    "Summarise how {word} travels from the request to the engine.",
)
WORDS = (
    "model",
    "timeout",
    "stream",
    "max_tokens",
    "api key",
    "tool call",
    "session",
    "usage",
    "image",
    "cancel",
)


def commit(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%h"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def seen_lines() -> set[str]:
    rows = [json.loads(x) for x in MAIN.read_text().splitlines() if x.strip()]
    return {
        line.strip()
        for r in rows
        for line in r["text"].splitlines()
        if len(line.strip()) >= 60
    }


def joined(files: list[Path], base: Path, rng: random.Random, used: set[str]) -> str:
    """Whole files in a seeded order, without those the main corpus took a piece of."""
    fresh = [
        f
        for f in sorted(files)
        if not {x.strip() for x in f.read_text(errors="ignore").splitlines()} & used
    ]
    rng.shuffle(fresh)
    return "\n\n".join(
        f"{f.relative_to(base)}\n\n{f.read_text(errors='ignore')}" for f in fresh[:60]
    )


def transcript(rng: random.Random, files: list[Path]) -> str:
    """An agent at work in this repository: a question, then reads and searches whose results are the real files."""
    out = "<|im_start|>system\nYou are a coding agent. Use the tools to answer; read before you conclude.<|im_end|>\n"

    def say(role: str, text: str) -> None:
        nonlocal out
        out += f"<|im_start|>{role}\n{text}<|im_end|>\n"

    def call(name: str, **args) -> None:
        say(
            "assistant",
            f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>",
        )

    order = rng.sample(files, len(files))
    for n, f in enumerate(order):
        lines = f.read_text().splitlines()
        if n % 4 == 0:
            say("user", rng.choice(ASKS).format(word=rng.choice(WORDS)))
        path = str(f.relative_to(ROOT))
        word = rng.choice(WORDS).split()[0]
        hits = [f"{path}:{i}:{x}" for i, x in enumerate(lines, 1) if word in x][:25]
        call("search", pattern=word, path=path)
        say(
            "user",
            "<tool_response>\n"
            + ("\n".join(hits) or "no matches")
            + "\n</tool_response>",
        )
        at = rng.randrange(0, max(1, len(lines) - 60))
        call("read_file", path=path, offset=at + 1, limit=120)
        body = "\n".join(
            f"{i:6d}\t{x}" for i, x in enumerate(lines[at : at + 120], at + 1)
        )
        say("user", f"<tool_response>\n{body}\n</tool_response>")
        if n % 4 == 3:
            say(
                "assistant",
                f"So far: `{path}` has {len(lines)} lines and mentions `{word}` {len(hits)} times. I will look at the callers next.",
            )
    return out


def main() -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(sys.argv[1])
    refs = Path(sys.argv[2])
    used = seen_lines()
    rows = []

    def add(
        name: str, group: str, text: str, source: str, *, start: bool = True
    ) -> None:
        """``TOKENS`` tokens from a line drawn by the seed (transcripts from their beginning)."""
        rng = random.Random(f"{SEED}-{name}")
        lines = [x for x in text.splitlines(keepends=True) if x.strip() not in used]
        text = "".join(lines)
        if start:
            starts, at = [], 0
            room = len(text) - TOKENS * 6
            for x in lines:
                if at <= room:
                    starts.append(at)
                at += len(x)
            text = text[rng.choice(starts) if starts else 0 :]
        enc = tok.encode(text[: TOKENS * 8], add_special_tokens=False)
        if len(enc.ids) < TOKENS:
            raise SystemExit(f"{name}: only {len(enc.ids)} tokens")
        text = text[: enc.offsets[TOKENS - 1][1]]
        rows.append(dict(id=name, group="long", kind=group, source=source, text=text))

    rng = random.Random(SEED)
    add(
        "text-01",
        "code",
        Path(tarfile.__file__).read_text(),
        f"CPython {platform.python_version()} Lib/tarfile.py (PSF)",
    )
    cpp = refs / "llama.cpp"
    add(
        "text-02",
        "code",
        joined(
            [f for f in (cpp / "src").glob("*.cpp") if f.name != "unicode-data.cpp"],
            cpp,
            rng,
            used,
        ),
        f"llama.cpp {commit(cpp)} src/*.cpp (MIT)",
    )
    go = refs / "ollama"
    add(
        "text-03",
        "code",
        joined(
            [f for f in (go / "server").glob("*.go") if "_test" not in f.name],
            go,
            rng,
            used,
        ),
        f"ollama {commit(go)} server/*.go (MIT)",
    )
    add(
        "text-04",
        "code",
        joined(
            [
                f
                for f in (ROOT / "frontend").rglob("*.tsx")
                if "node_modules" not in f.parts
            ],
            ROOT,
            rng,
            used,
        ),
        "this repository, frontend/**/*.tsx",
    )
    own = [
        f
        for d in ("yunshu_gateway", "yunshu_cli", "yunshu_console")
        for f in sorted((ROOT / "python" / d).rglob("*.py"))
        if f.stat().st_size > 4000
    ]
    for n in (5, 6, 7):
        add(
            f"text-{n:02d}",
            "agent",
            transcript(random.Random(f"{SEED}-agent-{n}"), own),
            "this repository, transcript written by this script",
            start=False,
        )
    zh = ROOT / "frontend"
    for n, lang in ((8, "zh-TW"), (9, "zh-CN")):
        files = [f for f in zh.rglob(f"*.{lang}*.mdx") if "node_modules" not in f.parts]
        add(
            f"text-{n:02d}",
            "zh",
            joined(files, ROOT, random.Random(f"{SEED}-{lang}"), used),
            f"this repository, frontend/**/*.{lang}.mdx",
        )
    vllm, sgl = refs / "vllm", refs / "sglang"
    add(
        "text-10",
        "prose",
        joined(list((vllm / "docs").rglob("*.md")), vllm, rng, used),
        f"vllm {commit(vllm)} docs/**/*.md (Apache-2.0)",
    )
    add(
        "text-11",
        "prose",
        joined(
            [*(sgl / "docs").rglob("*.md"), *(sgl / "docs").rglob("*.mdx")],
            sgl,
            rng,
            used,
        ),
        f"sglang {commit(sgl)} docs/**/*.md (Apache-2.0)",
    )
    add(
        "text-12",
        "tables",
        (ROOT / "docs/reports/PERF_TREND.md").read_text(),
        "this repository, docs/reports/PERF_TREND.md",
    )
    if len(rows) != 12 or any(
        {x.strip() for x in r["text"].splitlines()} & used for r in rows
    ):
        raise SystemExit("a line of the main corpus stands in a new text")
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    OUT.write_text(raw)
    for r in rows:
        print(
            r["id"],
            r["kind"],
            len(r["text"]),
            len(tok.encode(r["text"], add_special_tokens=False).ids),
            r["source"],
        )
    print(len(raw) // 1024, "KiB", hashlib.sha256(raw.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
