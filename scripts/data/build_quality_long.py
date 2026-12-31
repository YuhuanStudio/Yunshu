"""Build scripts/data/quality_long.jsonl: twelve more long texts for ``yunshu-verify quality`` (scripts/kldcap/qlong.py).

Why: the main corpus has two long windows, and on 2026-12-24 a correct kernel lay 4.4 % further from the exact result on those two. Whether that belongs to the kernel or to the
two texts can only be seen on others.

How they were chosen, before any number was computed on them: what the server is used for, 16,000 tokens each. Four of code (long files in Python, C++, Go and TypeScript), three
agent transcripts with tool results, two of Chinese and two of English prose, one document that is mostly tables. All public or written by us; no conversation of a user. The
place in each source comes from a seeded draw, not from reading. No line of 60 characters or more also stands in the main corpus (checked here).

**Forty since 2026-12-25, eight of each kind.** Sound arithmetic moves one text by about 4 % (prose 6 %), so the mean of the two texts a kind had was too coarse for a cap of 10 %. The first
twelve stay byte for byte; ``more`` adds 28, again from a seeded draw and before any number was computed on them. Each text has another source, or other files of it.

    python scripts/data/build_quality_long.py TOKENIZER_JSON REFERENCE_REPOS [more OTHER_REPOS]

``REFERENCE_REPOS`` holds the checkouts of llama.cpp (MIT), ollama (MIT), mlx and mlx-serve (MIT), vllm, sglang and kapitsa (Apache-2.0), ``OTHER_REPOS`` those of ACE-Step-1.5 (MIT),
PaddleOCR and diffusers (Apache-2.0); their commits are written into each row. ``tarfile.py`` is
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


def transcript(rng: random.Random, files: list[Path], root: Path = ROOT) -> str:
    """An agent at work in a repository: a question, then reads and searches whose results are the real files."""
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
        lines = f.read_text(errors="ignore").splitlines()
        if n % 4 == 0:
            say("user", rng.choice(ASKS).format(word=rng.choice(WORDS)))
        path = str(f.relative_to(root))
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


def adder(tok, used: set[str], rows: list[dict]):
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

    return add


def write(tok, rows: list[dict], used: set[str]) -> None:
    if any({x.strip() for x in r["text"].splitlines()} & used for r in rows):
        raise SystemExit("a line of the main corpus stands in a new text")
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    OUT.write_text(raw)
    for r in rows:
        n = len(tok.encode(r["text"], add_special_tokens=False).ids)
        print(r["id"], r["kind"], len(r["text"]), n, r["source"])
    print(len(raw) // 1024, "KiB", hashlib.sha256(raw.encode()).hexdigest()[:16])


def more(tok, refs: Path, others: Path) -> None:
    """Texts 13 to 40 behind the twelve that are there."""
    head = OUT.read_text().splitlines()[:12]
    rows = [json.loads(x) for x in head]
    # nor a line of the first twelve
    used = seen_lines() | {
        x.strip() for r in rows for x in r["text"].splitlines() if len(x.strip()) >= 60
    }
    fresh: list[dict] = []
    add = adder(tok, used, fresh)

    def files(repo: str, where: str, *patterns: str, skip: str = "_test") -> list[Path]:
        base = refs / repo / where
        got = {f for p in patterns for f in base.rglob(p)}
        return sorted(f for f in got if skip not in f.name and f.stat().st_size > 3000)

    def from_repo(name: str, kind: str, repo: str, licence: str, found: list[Path], what: str) -> None:  # fmt: skip
        root = refs / repo
        text = joined(found, root, random.Random(f"{SEED}-{name}"), used)
        add(name, kind, text, f"{repo} {commit(root)} {what} ({licence})")

    own = sorted(
        f
        for f in (ROOT / "python" / "yunshu_engine").rglob("*.py")
        if f.stat().st_size > 4000
    )
    # code: four more languages or repositories
    text = joined(own, ROOT, random.Random(f"{SEED}-text-13"), used)
    add("text-13", "code", text, "this repository, python/yunshu_engine/**/*.py")
    from_repo("text-14", "code", "mlx", "MIT", files("mlx", "mlx/backend/metal/kernels", "*.metal", "*.h"), "mlx/backend/metal/kernels")  # fmt: skip
    from_repo("text-15", "code", "vllm", "Apache-2.0", files("vllm", "rust", "*.rs"), "rust/**/*.rs")  # fmt: skip
    from_repo("text-16", "code", "sglang", "Apache-2.0", files("sglang", "python/sglang/srt", "*.py"), "python/sglang/srt/**/*.py")  # fmt: skip
    # agents: the same way of working in five other code bases
    tsx = [
        f for f in (ROOT / "frontend" / "src").rglob("*.tsx") if f.stat().st_size > 3000
    ]
    for name, root, found, source in (
        ("text-17", ROOT, own, "this repository, python/yunshu_engine"),
        ("text-18", ROOT, sorted(tsx), "this repository, frontend/src"),
        ("text-19", refs / "ollama", files("ollama", "server", "*.go"), f"ollama {commit(refs / 'ollama')} server (MIT)"),
        ("text-20", refs / "vllm", files("vllm", "vllm/v1", "*.py"), f"vllm {commit(refs / 'vllm')} vllm/v1 (Apache-2.0)"),
        ("text-21", refs / "llama.cpp", files("llama.cpp", "src", "*.cpp", skip="unicode-data"), f"llama.cpp {commit(refs / 'llama.cpp')} src (MIT)"),
    ):  # fmt: skip
        text = transcript(random.Random(f"{SEED}-{name}"), found, root)
        add(name, "agent", text, f"{source}, transcript written by this script", start=False)  # fmt: skip
    # Chinese: our own pages and the console's words (without the settings page, which is a table of English names), nothing in both scripts; then four others
    web = ROOT / "frontend"
    ours = [f for f in web.rglob("*.zh-TW.mdx") if "node_modules" not in f.parts]
    ours = [f for f in ours if not f.name.startswith("configuration")]
    ours += (web / "src" / "i18n" / "locales" / "zh-TW").glob("*.ts")
    ours = [
        f for f in ours if not {x.strip() for x in f.read_text().splitlines()} & used
    ]
    ours.sort(key=lambda f: (-f.stat().st_size, str(f)))
    for n, (name, lang) in enumerate((("text-22", "zh-TW"), ("text-23", "zh-CN"))):
        found = [Path(str(f).replace("zh-TW", lang)) for f in ours[n::2]]
        text = joined([f for f in found if f.is_file()], ROOT, random.Random(f"{SEED}-{name}"), used)  # fmt: skip
        add(name, "zh", text, f"this repository, frontend, pages and interface words in {lang}")  # fmt: skip

    def chinese(repo: str, where: str) -> list[Path]:
        got = []
        for f in sorted((others / repo / where).rglob("*.md")):
            t = f.read_text(errors="ignore")
            if len(t) > 1500 and sum("\u4e00" <= c <= "\u9fff" for c in t) > 0.15 * len(
                t
            ):
                got.append(f)
        return got

    for name, repo, where, licence, part in (
        ("text-24", "PaddleOCR", "docs", "Apache-2.0", slice(0, None, 2)),
        ("text-25", "ACE-Step-1.5", "docs/zh", "MIT", slice(None)),
        ("text-26", "diffusers", "docs/source/zh", "Apache-2.0", slice(None)),
        ("text-27", "PaddleOCR", "docs", "Apache-2.0", slice(1, None, 2)),
    ):
        root = others / repo
        text = joined(
            chinese(repo, where)[part], root, random.Random(f"{SEED}-{name}"), used
        )
        add(name, "zh", text, f"{repo} {commit(root)} {where}, pages in Chinese ({licence})")  # fmt: skip
    # prose
    from_repo("text-28", "prose", "llama.cpp", "MIT", files("llama.cpp", "docs", "*.md"), "docs/**/*.md")  # fmt: skip
    from_repo("text-29", "prose", "ollama", "MIT", files("ollama", "docs", "*.md", "*.mdx"), "docs")  # fmt: skip
    from_repo("text-30", "prose", "mlx", "MIT", files("mlx", "docs/src", "*.rst"), "docs/src/**/*.rst")  # fmt: skip
    from_repo("text-31", "prose", "kapitsa", "Apache-2.0", files("kapitsa", "docs/research", "*.md"), "docs/research/*.md")  # fmt: skip
    guides = [
        f
        for f in (ROOT / "docs" / "guides").glob("*.md")
        if f.name not in ("API_SURFACE.md", "VERIFICATION.md")
    ]
    text = joined(guides, ROOT, random.Random(f"{SEED}-text-32"), used)
    add("text-32", "prose", text, "this repository, docs/guides/*.md")
    from_repo("text-33", "prose", "mlx-serve", "MIT", [f for f in files("mlx-serve", "docs", "*.md", skip="plugin-abi") if "zh-CN" not in f.parts], "docs, English")  # fmt: skip
    # tables
    for name, repo, path, licence in (
        ("text-34", "vllm", "docs/models/supported_models.md", "Apache-2.0"),
        ("text-35", "llama.cpp", "docs/ops/Metal.csv", "MIT"),
        ("text-36", "kapitsa", "bench/community/RESULTS.md", "Apache-2.0"),
        ("text-37", "kapitsa", "bench/README.md", "Apache-2.0"),
        ("text-40", "mlx-serve", "docs/plugin-abi.md", "MIT"),
    ):
        text = (refs / repo / path).read_text()
        add(name, "tables", text, f"{repo} {commit(refs / repo)} {path} ({licence})")
    for name, path in (
        ("text-38", "frontend/docs/guides/configuration.mdx"),
        ("text-39", "docs/guides/API_SURFACE.md"),
    ):
        add(name, "tables", (ROOT / path).read_text(), f"this repository, {path}")
    write(tok, rows + sorted(fresh, key=lambda r: r["id"]), seen_lines())


def main() -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(sys.argv[1])
    refs = Path(sys.argv[2])
    if sys.argv[3:4] == ["more"]:
        return more(tok, refs, Path(sys.argv[4]))
    used = seen_lines()
    rows: list[dict] = []
    add = adder(tok, used, rows)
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
    write(tok, rows, used)


if __name__ == "__main__":
    main()
