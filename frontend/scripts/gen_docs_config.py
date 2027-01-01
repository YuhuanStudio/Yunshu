"""Generate the configuration guide of the console's 文件 section from the settings registry (CPU only).

Same source as docs/CONFIGURATION.md (scripts/gen_config_docs.py), rendered as three MDX pages:
frontend/docs/guides/configuration{,.zh-TW,.zh-CN}.mdx (committed). ``--check`` fails when a committed
page no longer matches the registry (tests/unit/test_docs_config.py runs it); without it the pages
are rewritten.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
OUT = ROOT / "frontend" / "docs" / "guides"

spec = importlib.util.spec_from_file_location(
    "gen_config_docs", ROOT / "scripts" / "gen_config_docs.py"
)
assert spec and spec.loader
gcd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gcd)

TITLES = (
    (
        "Configuration",
        "Every setting of Yunshu, what it changes and its default.",
    ),
    ("設定", "Yunshu 的所有設定、各自的作用與預設值。"),
    ("配置", "Yunshu 的所有设置、各自的作用与默认值。"),
)
SUFFIX = ("", ".zh-TW", ".zh-CN")


def mdx_safe(line: str) -> str:
    """Escape characters MDX would read as JSX/expressions, outside inline code."""
    parts = line.split("`")
    for i in range(0, len(parts), 2):
        parts[i] = (
            parts[i]
            .replace("{", "&#123;")
            .replace("}", "&#125;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
    return "`".join(parts)


def sanitize(text: str) -> str:
    out, fenced = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
            out.append(line)
        elif fenced:
            out.append(line)
        else:
            out.append(mdx_safe(line).replace("&lt;br /&gt;", gcd.BREAK))
    return "\n".join(out)


def render_pages() -> dict[str, str]:
    pages: dict[str, str] = {}
    for suffix, lang, (title, desc) in zip(SUFFIX, gcd.LANGS, TITLES, strict=True):
        body = sanitize(gcd.render(lang).strip())
        pages[f"configuration{suffix}.mdx"] = (
            f"---\ntitle: {title}\ndescription: {desc}\n---\n\n{body}\n"
        )
    return pages


def main(check: bool = False) -> int:
    pages = render_pages()
    if check:
        stale = [
            n
            for n, text in pages.items()
            if not (OUT / n).is_file() or (OUT / n).read_text() != text
        ]
        for n in stale:
            print(f"stale: frontend/docs/guides/{n}")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for n, text in pages.items():
        (OUT / n).write_text(text)
    print("wrote configuration pages (en, zh-TW, zh-CN)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--check" in sys.argv))
